from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_ROOT = BASE_DIR / "evaluation" / "results"

EXPERIMENT_CONDITIONS = [
    "with_rag",
    "without_rag",
]


def summarize_condition(experiment_condition: str) -> None:
    results_dir = RESULTS_ROOT / experiment_condition

    input_csv = results_dir / "local_llm_judge_scores.csv"
    output_csv = results_dir / "local_eval_summary.csv"

    if not input_csv.exists():
        print(f"No evaluation scores found for: {experiment_condition}")
        print(f"Expected file: {input_csv}")
        return

    df = pd.read_csv(input_csv)

    metrics = [
        {
            "Metric": "Faithfulness",
            "Average Score": df["faithfulness_score"].mean(),
        },
        {
            "Metric": "Answer Relevancy",
            "Average Score": df["answer_relevancy_score"].mean(),
        },
        {
            "Metric": "Hallucination Control",
            "Average Score": df["hallucination_control_score"].mean(),
        },
        {
            "Metric": "LLM Judge",
            "Average Score": df["overall_judge_score"].mean(),
        },
    ]

    summary = pd.DataFrame(metrics).round(2)

    print()
    print(f"Summary for: {experiment_condition}")
    print(summary)
    print()

    summary.to_csv(output_csv, index=False)

    print(f"Saved summary to: {output_csv}")


def main() -> None:
    for experiment_condition in EXPERIMENT_CONDITIONS:
        summarize_condition(experiment_condition)


if __name__ == "__main__":
    main()