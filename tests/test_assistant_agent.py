from agents.agent_state import AgentState
from agents.assistant_agent import AssistantAgent


def main():

    state = AgentState()

    state.objective = (
        "Review the applicant submission and improve it."
    )

    state.model_name = "qwen2.5:14b"

    state.use_rag = False

    state.selected_section = "All External Data sections"

    state.review_mode = "Completeness review"

    state.remember(
        "review_inputs",
        {
            "applicant_description": "This is a sample submission.",
            "purpose_of_use": "Research.",
            "variable_inventory": "Age, Gender",
            "metadata": "",
            "template_guidance": "",
            "param_text": "",
        },
    )

    agent = AssistantAgent()

    state = agent.run(state)

    print("=" * 60)
    print("Generated Plan")
    print("=" * 60)

    for step in state.plan:
        print(step)

    print("\nCompleted Steps")
    print(state.completed_steps)

    print("\nWorkflow Complete")
    print(state.is_complete)

    print("\nNeeds Improvement")
    print(state.needs_improvement)

    print("\nTool History")

    for execution in state.tool_history:
        print(
            execution.tool_name,
            execution.status,
            execution.message,
        )


if __name__ == "__main__":
    main()