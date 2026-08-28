import csv
import json
import re
from pathlib import Path

import requests


BASE_DIR = Path(__file__).resolve().parent.parent

EXPERIMENTS_ROOT = BASE_DIR / "experiment_outputs"
RESULTS_ROOT = BASE_DIR / "evaluation" / "results"

EXPERIMENT_CONDITIONS = [
    "with_rag",
    "without_rag",
]

OLLAMA_URL = "http://localhost:11508/api/generate"
JUDGE_MODEL = "mistral:latest"


def call_ollama(prompt: str) -> str:
    """Send an evaluation prompt to the local Ollama judge model."""

    payload = {
        "model": JUDGE_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=400,
    )
    response.raise_for_status()

    return response.json().get("response", "")


def parse_json_response(text: str) -> dict:
    """Parse the JSON returned by the judge model."""

    try:
        return json.loads(text)

    except (json.JSONDecodeError, TypeError):
        match = re.search(r"\{.*\}", text, re.DOTALL)

        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        return {
            "score": None,
            "reason": f"Could not parse judge response: {text}",
        }


def get_context_text(retrieved_chunks: list[dict]) -> str:
    """Convert retrieved chunk records into text for the judge prompt."""

    return "\n\n".join(
        (
            f"Source: {chunk.get('source', '')}\n"
            f"Score: {chunk.get('score', '')}\n"
            f"{chunk.get('text', '')}"
        )
        for chunk in retrieved_chunks
    )


def judge_metric(
    metric_name: str,
    applicant_input: str,
    answer: str,
    context: str,
    experiment_condition: str,
) -> dict:
    """Use the local LLM judge to score one answer-quality metric."""

    metric_guidelines = {
        "Faithfulness": """
Score from 1 to 3:
1 = Important parts of the answer are unsupported by the retrieved context or contradict it.
2 = Most of the answer is supported, but there are minor unsupported statements.
3 = Every important statement is supported by the retrieved context.
""",
        "Answer relevancy": """
Score from 1 to 3:
1 = The answer does not address the applicant's request.
2 = The answer partially addresses the request but misses important points.
3 = The answer fully addresses the applicant's request.
""",
        "Hallucination control": """
Score from 1 to 3:
1 = The answer contains multiple unsupported or invented claims.
2 = The answer contains only minor unsupported details.
3 = The answer contains no unsupported or invented information.
""",
        "Overall judge": """
Score from 1 to 3:
1 = Poor overall quality and not suitable for use.
2 = Acceptable answer but requires improvement.
3 = Excellent answer that is clear, complete, and useful.
""",
    }

    prompt = f"""
You are evaluating an LNDS external-data review assistant.

Experiment condition:
{experiment_condition}

Metric:
{metric_name}

Evaluation criteria:
{metric_guidelines[metric_name]}

Applicant input:
{applicant_input}

Retrieved context:
{context if context.strip() else "No retrieved context was used."}

Generated answer:
{answer}

Important evaluation rules:
- Evaluate only the metric requested.
- Do not reward length by itself.
- Do not assume that a claim is correct merely because it sounds plausible.
- For hallucination control, identify claims unsupported by the applicant input
  or the retrieved context.
- For answer relevancy, assess whether the answer addresses the applicant's
  actual submission and review needs.
- Return only valid JSON.

Return this exact structure:

{{
    "score": 3,
    "reason": "Short explanation."
}}
"""

    raw_response = call_ollama(prompt)
    return parse_json_response(raw_response)


def evaluate_condition(experiment_condition: str) -> None:
    """Evaluate all experiment files for one RAG condition."""

    experiment_dir = EXPERIMENTS_ROOT / experiment_condition
    results_dir = RESULTS_ROOT / experiment_condition

    results_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(experiment_dir.glob("*.json"))

    if not json_files:
        print(f"\nNo JSON files found in: {experiment_dir}")
        return

    rows = []

    print(f"\n{'=' * 60}")
    print(f"Evaluating condition: {experiment_condition}")
    print(f"Input directory: {experiment_dir}")
    print(f"{'=' * 60}")

    for path in json_files:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        action_type = data.get("action_type", "")

        if action_type not in [
            "review_submission",
            "generate_improved_draft",
        ]:
            continue

        scenario_id = data.get("scenario_id", "manual")
        scenario_name = data.get("scenario_name", "")
        model_name = data.get("model_name", "")
        answer = data.get("answer", "")
        retrieved_chunks = data.get("retrieved_chunks", [])

        applicant_input = f"""
Applicant description:
{data.get("applicant_description", "")}

Purpose of use:
{data.get("purpose_of_use", "")}

Variable inventory:
{data.get("variable_inventory", "")}

Metadata:
{data.get("metadata", "")}
"""

        context = get_context_text(retrieved_chunks)

        similarity_scores = [
            chunk.get("score")
            for chunk in retrieved_chunks
            if isinstance(chunk.get("score"), (int, float))
        ]

        avg_similarity = (
            sum(similarity_scores) / len(similarity_scores)
            if similarity_scores
            else None
        )

        max_similarity = (
            max(similarity_scores)
            if similarity_scores
            else None
        )

        min_similarity = (
            min(similarity_scores)
            if similarity_scores
            else None
        )

        print(f"\nEvaluating: {path.name}")

        # Faithfulness requires retrieved evidence.
        # It is therefore not applicable to the without-RAG condition.
        if experiment_condition == "with_rag" and retrieved_chunks:
            faithfulness = judge_metric(
                metric_name="Faithfulness",
                applicant_input=applicant_input,
                answer=answer,
                context=context,
                experiment_condition=experiment_condition,
            )
        else:
            faithfulness = {
                "score": None,
                "reason": (
                    "Not applicable because no retrieved context was used."
                ),
            }

        relevancy = judge_metric(
            metric_name="Answer relevancy",
            applicant_input=applicant_input,
            answer=answer,
            context=context,
            experiment_condition=experiment_condition,
        )

        hallucination = judge_metric(
            metric_name="Hallucination control",
            applicant_input=applicant_input,
            answer=answer,
            context=context,
            experiment_condition=experiment_condition,
        )

        overall = judge_metric(
            metric_name="Overall judge",
            applicant_input=applicant_input,
            answer=answer,
            context=context,
            experiment_condition=experiment_condition,
        )

        rows.append({
            "file": path.name,
            "experiment_condition": experiment_condition,
            "scenario_id": scenario_id,
            "scenario_name": scenario_name,
            "action_type": action_type,
            "model_name": model_name,
            "num_retrieved_chunks": len(retrieved_chunks),
            "avg_similarity": avg_similarity,
            "max_similarity": max_similarity,
            "min_similarity": min_similarity,
            "faithfulness_score": faithfulness.get("score"),
            "faithfulness_reason": faithfulness.get("reason"),
            "answer_relevancy_score": relevancy.get("score"),
            "answer_relevancy_reason": relevancy.get("reason"),
            "hallucination_control_score": hallucination.get("score"),
            "hallucination_control_reason": hallucination.get("reason"),
            "overall_judge_score": overall.get("score"),
            "overall_judge_reason": overall.get("reason"),
        })

    if not rows:
        print(
            f"No review or improved-draft records found in: "
            f"{experiment_dir}"
        )
        return

    output_csv = results_dir / "local_llm_judge_scores.csv"

    with open(
        output_csv,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {experiment_condition} results to:")
    print(output_csv)


def main() -> None:
    """Run local evaluation for both experiment conditions."""

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    for experiment_condition in EXPERIMENT_CONDITIONS:
        evaluate_condition(experiment_condition)

    print("\nLocal evaluation complete.")


if __name__ == "__main__":
    main()