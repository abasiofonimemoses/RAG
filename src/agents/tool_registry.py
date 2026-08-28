"""
tool_registry.py

Central registry of all tools available to the AI agent.

The planner outputs tool names as strings.
The executor uses this registry to map those names
to concrete tool implementations.
"""

from tools.review_tool import ReviewTool
from tools.draft_tool import DraftTool
from tools.knowledge_tool import KnowledgeTool

class ToolRegistry:
    """
    Registry responsible for managing all available tools.
    """

    def __init__(self):
        self._tools = {
            ReviewTool.name: ReviewTool(),
            DraftTool.name: DraftTool(),
            KnowledgeTool.name: KnowledgeTool(),
        }

    def get_tool(self, tool_name: str):
        """
        Retrieve a tool by its name.

        Parameters
        ----------
        tool_name : str
            Name of the tool produced by the planner.

        Returns
        -------
        BaseTool
            Instance of the requested tool.

        Raises
        ------
        ValueError
            If the tool does not exist.
        """

        tool = self._tools.get(tool_name)

        if tool is None:
            raise ValueError(
                f"Unknown tool '{tool_name}'."
            )

        return tool

    def list_tools(self):
        """
        Return the names of all registered tools.
        """

        return list(self._tools.keys())