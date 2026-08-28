from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_ROOT = BASE_DIR / "evaluation" / "results"

EXPERIMENT_CONDITIONS = [
    "with_rag",
    "without_rag",
]

HUMAN_METRICS = {
    "Missing Issue Detection": "missing_issue_detection",
    "Usefulness": "usefulness",
    "Clarity": "clarity",
    "Template Compliance": "template_compliance",
    "Hallucination Control": "hallucination_control",
}


def summarize_condition(experiment_condition: str) -> None:
    results_dir = RESULTS_ROOT / experiment_condition

    input_csv = results_dir / "human_eval.csv"
    output_csv = results_dir / "human_eval_summary.csv"

    if not input_csv.exists():
        print(f"\nNo human evaluation file found for: {experiment_condition}")
        print(f"Expected file: {input_csv}")
        return

    df = pd.read_csv(input_csv)

    required_columns = list(HUMAN_METRICS.values())
    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        print(f"\nCannot summarize: {experiment_condition}")
        print(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )
        return

    summary_rows = []

    for metric_name, column_name in HUMAN_METRICS.items():
        summary_rows.append({
            "Metric": metric_name,
            "Average Score": df[column_name].mean(),
        })

    summary = pd.DataFrame(summary_rows)
    summary["Average Score"] = summary["Average Score"].round(2)

    print()
    print(f"Human evaluation summary for: {experiment_condition}")
    print(summary)
    print()

    summary.to_csv(
        output_csv,
        index=False,
    )

    print(f"Saved summary to: {output_csv}")


def main() -> None:
    for experiment_condition in EXPERIMENT_CONDITIONS:
        summarize_condition(experiment_condition)

    print("\nHuman evaluation summarization complete.")


if __name__ == "__main__":
    main()