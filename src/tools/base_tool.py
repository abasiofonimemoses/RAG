"""
base_tool.py

Defines the common interface implemented by every executable agent tool.

The executor interacts with tools through this interface without needing
to know the internal implementation of each tool.
"""

from abc import ABC, abstractmethod

from agents.agent_state import AgentState


class BaseTool(ABC):
    """
    Abstract base class for all tools available to the AI agent.

    Every concrete tool must provide:

    - a unique ``name`` matching the tool name produced by the planner;
    - a human-readable ``description``;
    - an ``execute`` method that receives and updates the agent state.
    """

    name: str
    description: str

    @abstractmethod
    def execute(self, state: AgentState) -> None:
        """
        Execute the tool and update the shared agent state.

        Parameters
        ----------
        state:
            The current state of the agent. Concrete tools should read the
            inputs they require from this object and store their results
            back in it.

        Raises
        ------
        ValueError
            If required information is missing from the agent state.

        RuntimeError
            If execution fails unexpectedly.
        """

        raise NotImplementedError