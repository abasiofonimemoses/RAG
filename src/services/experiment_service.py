import csv
import json

from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

def save_experiment_result(
    scenario_id,
    scenario_name,
    action_type,
    model_name,
    review_scope,
    review_mode,
    use_rag,
    top_k,
    applicant_description,
    purpose_of_use,
    variable_inventory,
    metadata,
    user_question,
    prompt,
    answer,
    retrieved_chunks
):
   
    experiment_condition = "with_rag" if use_rag else "without_rag"

    output_dir = BASE_DIR / "experiment_outputs" / experiment_condition
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    safe_scenario = scenario_id.strip() if scenario_id.strip() else "manual"
    run_id = f"{safe_scenario}_{timestamp}_{action_type}"

    json_path = output_dir / f"{run_id}.json"
    csv_path = output_dir / "experiment_log.csv"

    record = {
        "scenario_id": scenario_id,
        "scenario_name": scenario_name,
        "run_id": run_id,
        "timestamp": timestamp,
        "action_type": action_type,
        "model_name": model_name,
        "review_scope": review_scope,
        "review_mode": review_mode,
        "use_rag": use_rag,
        "experiment_condition": experiment_condition,
        "top_k": top_k,
        "applicant_description": applicant_description,
        "purpose_of_use": purpose_of_use,
        "variable_inventory": variable_inventory,
        "metadata": metadata,
        "user_question": user_question,
        "prompt": prompt,
        "answer": answer,
        "retrieved_chunks": retrieved_chunks
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)

    csv_exists = csv_path.exists()

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        fieldnames = [
            "scenario_id",
            "scenario_name",
            "run_id",
            "timestamp",
            "action_type",
            "model_name",
            "review_scope",
            "review_mode",
            "use_rag",
            "experiment_condition",
            "top_k",
            "json_file"
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not csv_exists:
            writer.writeheader()

        writer.writerow({
            "scenario_id": scenario_id,
            "scenario_name": scenario_name,
            "run_id": run_id,
            "timestamp": timestamp,
            "action_type": action_type,
            "model_name": model_name,
            "review_scope": review_scope,
            "review_mode": review_mode,
            "use_rag": use_rag,
            "experiment_condition": experiment_condition,
            "top_k": top_k,
            "json_file": str(json_path)
        })

    return json_path