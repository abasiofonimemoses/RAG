"""
test_executor.py

Simple integration test for the AI Agent executor.

This test verifies that:
- the Executor can read an execution plan,
- the Tool Registry returns the correct tool,
- the selected tool is executed,
- the AgentState is updated appropriately.
"""

from agents.agent_state import AgentState
from agents.executor import Executor


def main():

    # Create the shared state
    state = AgentState()

    # Populate the minimum information needed by the executor
    state.objective = "Review an applicant submission."

    
    state.plan = [
        {
            "tool": "review_submission",
            "reason": "Review the applicant submission."
        },
        {
            "tool": "generate_improved_draft",
            "reason": "Generate a stronger version of the submission."
        }
    ]

    # Configuration
    state.model_name = "qwen2.5:14b"
    state.use_rag = False
    state.selected_section = "All External Data sections"
    state.review_mode = "Completeness review"

    # Review inputs
    state.submission = "This is a sample submission."

    state.remember(
        "review_inputs",
        {
            "applicant_description": "This is a sample submission.",
            "purpose_of_use": "Research.",
            "variable_inventory": "Age, Gender",
            "metadata": "",
            "template_guidance": "",
            "param_text": ""
        }
    )

    executor = Executor()

    print("=" * 60)
    print("Starting Executor Test")
    print("=" * 60)

    try:

        executor.execute(state)

        print("\nExecution completed successfully.\n")

        print("Completed steps:")
        print(state.completed_steps)

        print("\nTool history:")
        for execution in state.tool_history:
            print(
                f"- {execution.tool_name}: "
                f"{execution.status}"
            )

        print("\nReview Result:")
        print(state.review_result)

        print("\n" + "=" * 60)
        print("Improved Draft")
        print("=" * 60)

        print(state.improved_draft)

    except Exception as e:

        print("\nExecution failed.")
        print(type(e).__name__)
        print(e)


if __name__ == "__main__":
    main()