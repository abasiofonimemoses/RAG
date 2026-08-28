"""
assistant_agent.py

High-level orchestrator for the External Data AI Agent.

The AssistantAgent coordinates the planner and executor while
maintaining the shared AgentState.
"""

from agents.agent_state import AgentState
from agents.executor import Executor
from agents.planner import create_plan
from agents.reflection import Reflection

class AssistantAgent:
    """
    High-level AI Agent.

    Responsibilities:
    - Generate an execution plan.
    - Execute the required tools.
    - Return the updated AgentState.
    """

    def __init__(self):
        self.executor = Executor()
        self.reflection = Reflection()

    def run(self, state: AgentState) -> AgentState:
        """
        Execute the complete AI Agent workflow.

        Parameters
        ----------
        state : AgentState

        Returns
        -------
        AgentState
        """

        plan = create_plan(
            objective=state.objective,
            model_name=state.model_name,
        )

        state.plan = plan["steps"]

        self.executor.execute(state)

        self.reflection.evaluate(state)

        return state