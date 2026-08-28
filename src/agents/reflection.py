"""
reflection.py

Evaluates whether the AI Agent completed its workflow successfully.

The Reflection component inspects the AgentState after execution and
determines whether the workflow completed successfully or whether
additional action is required.
"""

from agents.agent_state import AgentState


class Reflection:
    """
    Rule-based reflection component.
    """

    def evaluate(self, state: AgentState) -> AgentState:
        """
        Evaluate execution results.

        Parameters
        ----------
        state : AgentState

        Returns
        -------
        AgentState
        """

        state.is_complete = True
        state.needs_improvement = False

        # Check every executed tool
        for execution in state.tool_history:

            if execution.status.lower() != "success":
                state.is_complete = False
                state.needs_improvement = True

                return state

        # Check required outputs

        if (
            "review_submission" in state.completed_steps
            and state.review_result is None
        ):
            state.is_complete = False
            state.needs_improvement = True

        if (
            "generate_improved_draft" in state.completed_steps
            and not state.improved_draft.strip()
        ):
            state.is_complete = False
            state.needs_improvement = True

        if (
            "knowledge_assistant" in state.completed_steps
            and not state.final_response.strip()
        ):
            state.is_complete = False
            state.needs_improvement = True

        return state