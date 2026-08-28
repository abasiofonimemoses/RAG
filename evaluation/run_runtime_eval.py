import json
import time
import csv
from pathlib import Path

import requests


OLLAMA_URL = "http://localhost:11508/api/generate"

MODELS = [
    "qwen2.5:14b",
    "mistral:latest",
    "llama3.2:latest"
]

EXPERIMENT_DIR = Path("experiment_outputs")


def load_test_prompts():
    test_prompts = []

    for path in sorted(EXPERIMENT_DIR.glob("S*_*.json")):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if data.get("action_type") != "review_submission":
            continue

        prompt = data.get("prompt", "")

        if not prompt.strip():
            continue

        test_prompts.append({
            "id": data.get("scenario_id", "manual"),
            "scenario_name": data.get("scenario_name", ""),
            "source_file": path.name,
            "prompt": prompt
        })

    return test_prompts


def call_ollama(model, prompt):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }

    start = time.perf_counter()
    response = requests.post(OLLAMA_URL, json=payload, timeout=300)
    end = time.perf_counter()

    response.raise_for_status()
    data = response.json()

    total_runtime_sec = end - start

    prompt_tokens = data.get("prompt_eval_count", 0)
    generation_tokens = data.get("eval_count", 0)

    prompt_duration_ns = data.get("prompt_eval_duration", 0)
    generation_duration_ns = data.get("eval_duration", 0)
    load_duration_ns = data.get("load_duration", 0)
    total_duration_ns = data.get("total_duration", 0)

    prompt_duration_sec = prompt_duration_ns / 1e9 if prompt_duration_ns else 0
    generation_duration_sec = generation_duration_ns / 1e9 if generation_duration_ns else 0
    load_duration_sec = load_duration_ns / 1e9 if load_duration_ns else 0
    ollama_total_duration_sec = total_duration_ns / 1e9 if total_duration_ns else total_runtime_sec

    prompt_tokens_per_sec = (
        prompt_tokens / prompt_duration_sec if prompt_duration_sec > 0 else 0
    )

    generation_tokens_per_sec = (
        generation_tokens / generation_duration_sec if generation_duration_sec > 0 else 0
    )

    total_tokens = prompt_tokens + generation_tokens

    total_tokens_per_sec = (
        total_tokens / ollama_total_duration_sec if ollama_total_duration_sec > 0 else 0
    )

    return {
        "response": data.get("response", ""),
        "model": model,
        "total_runtime_sec_python": round(total_runtime_sec, 3),
        "total_runtime_sec_ollama": round(ollama_total_duration_sec, 3),
        "model_load_time_sec": round(load_duration_sec, 3),
        "prompt_tokens": prompt_tokens,
        "generation_tokens": generation_tokens,
        "total_tokens": total_tokens,
        "prompt_tokens_per_sec": round(prompt_tokens_per_sec, 3),
        "generation_tokens_per_sec": round(generation_tokens_per_sec, 3),
        "total_tokens_per_sec": round(total_tokens_per_sec, 3)
    }


def main():
    output_dir = Path("evaluation/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    test_prompts = load_test_prompts()

    if not test_prompts:
        print("No benchmark scenario prompts found.")
        print("Expected files like: experiment_outputs/S1_..._review_submission.json")
        return

    print(f"Loaded {len(test_prompts)} review prompts for benchmarking.")

    rows = []
    full_outputs = []

    for model in MODELS:
        for item in test_prompts:
            print(f"Running {item['id']} with {model}...")

            result = call_ollama(model, item["prompt"])

            row = {
                "test_id": item["id"],
                "scenario_name": item["scenario_name"],
                "source_file": item["source_file"],
                "model": result["model"],
                "total_runtime_sec_python": result["total_runtime_sec_python"],
                "total_runtime_sec_ollama": result["total_runtime_sec_ollama"],
                "model_load_time_sec": result["model_load_time_sec"],
                "prompt_tokens": result["prompt_tokens"],
                "generation_tokens": result["generation_tokens"],
                "total_tokens": result["total_tokens"],
                "prompt_tokens_per_sec": result["prompt_tokens_per_sec"],
                "generation_tokens_per_sec": result["generation_tokens_per_sec"],
                "total_tokens_per_sec": result["total_tokens_per_sec"]
            }

            rows.append(row)

            full_outputs.append({
                "test_id": item["id"],
                "scenario_name": item["scenario_name"],
                "source_file": item["source_file"],
                "prompt": item["prompt"],
                **result
            })

    csv_path = output_dir / "runtime_eval_results.csv"
    json_path = output_dir / "runtime_eval_outputs.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_outputs, f, indent=2, ensure_ascii=False)

    print("\nEvaluation complete.")
    print(f"CSV saved to: {csv_path}")
    print(f"JSON saved to: {json_path}")


if __name__ == "__main__":
    main()