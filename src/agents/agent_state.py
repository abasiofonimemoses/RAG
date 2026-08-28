"""
agent_state.py

Defines the shared state used by the External Data AI Agent.

Every component of the agent (planner, executor, reflection, tools)
reads from and writes to this state object.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolExecution:
    """
    Stores information about one tool execution.
    """

    tool_name: str
    status: str
    message: str = ""


@dataclass
class AgentState:
    """
    Shared state of the AI agent.

    This object is passed between all components of the agent
    so they can share information during execution.
    """

    # User Request
    objective: str = ""
    submission: str = ""

    # Planning
    plan: List[Dict[str, str]] = field(default_factory=list)
    completed_steps: List[str] = field(default_factory=list)

    # Application Configuration
    model_name: str = ""
    use_rag: bool = True
    top_k: int = 5
    selected_section: str = ""
    review_mode: str = ""

    # Retrieved Information
    retrieved_chunks: List[Any] = field(default_factory=list)
    retrieved_context: str = ""

    # Tool Outputs
    review_result: Optional[Any] = None
    improved_draft: str = ""
    recommendations: str = ""
    final_response: str = ""

    # Reflection
    needs_improvement: bool = False
    is_complete: bool = False

    # Execution History
    tool_history: List[ToolExecution] = field(default_factory=list)

    # Shared Memory
    memory: Dict[str, Any] = field(default_factory=dict)

    def add_completed_step(self, step: str):
        """
        Mark a workflow step as completed.
        """
        self.completed_steps.append(step)

    def add_tool_execution(
        self,
        tool_name: str,
        status: str,
        message: str = ""
    ):
        """
        Record execution of a tool.
        """
        self.tool_history.append(
            ToolExecution(
                tool_name=tool_name,
                status=status,
                message=message
            )
        )

    def remember(self, key: str, value: Any):
        """
        Store reusable information.
        """
        self.memory[key] = value

    def recall(self, key: str, default=None):
        """
        Retrieve stored information.
        """
        return self.memory.get(key, default)