from agents.planner import create_plan

MODEL = "qwen2.5:14b"

objective = (
    "Review my submission and improve it if necessary."
)

plan = create_plan(
    objective=objective,
    model_name=MODEL
)

print(plan)