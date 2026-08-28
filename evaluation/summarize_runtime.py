import pandas as pd

df = pd.read_csv(
    "evaluation/results/runtime_eval_results.csv"
)

summary = (
    df
    .groupby("model")
    .agg(
        avg_model_load_time=(
            "model_load_time_sec",
            "mean"
        ),
        avg_total_runtime=(
            "total_runtime_sec_python",
            "mean"
        ),
        avg_prompt_tokens=(
            "prompt_tokens",
            "mean"
        ),
        avg_generation_tokens=(
            "generation_tokens",
            "mean"
        ),
        avg_total_tokens=(
            "total_tokens",
            "mean"
        ),
        avg_prompt_tps=(
            "prompt_tokens_per_sec",
            "mean"
        ),
        avg_generation_tps=(
            "generation_tokens_per_sec",
            "mean"
        ),
        avg_total_tps=(
            "total_tokens_per_sec",
            "mean"
        )
    )
    .round(3)
)

print()
print(summary)
print()

summary.to_csv(
    "evaluation/results/runtime_summary.csv"
)

print(
    "Saved runtime summary."
)