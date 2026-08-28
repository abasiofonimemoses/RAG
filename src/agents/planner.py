"""
planner.py

Generates and validates an execution plan for the External Data AI Agent.

The planner decides which registered tools are required to satisfy the
user's objective. It does not execute any tools itself.
"""

from typing import Any

from services.llm_service import LLMServiceError, generate_response


ALLOWED_TOOLS = {
    "review_submission": {
        "purpose": (
            "Evaluate a submitted section for completeness, clarity, "
            "consistency, and alignment with relevant guidance."
        ),
        "use_when": (
            "The user asks for a review, assessment, validation, checking, "
            "or identification of weaknesses."
        ),
        "do_not_use_when": (
            "The user has not provided a submission and only wants a "
            "general explanation."
        ),
    },
    "generate_improved_draft": {
        "purpose": (
            "Produce a revised version of the user's submission that "
            "addresses identified weaknesses."
        ),
        "use_when": (
            "The user explicitly asks for an improved draft, or a review "
            "may identify issues that require correction."
        ),
        "do_not_use_when": (
            "The user only asks for an explanation, or explicitly requests "
            "review without rewriting."
        ),
    },
    "knowledge_assistant": {
        "purpose": (
            "Answer a specific question or explain External Data concepts "
            "using retrieved guidance."
        ),
        "use_when": (
            "The user's objective is primarily a factual question, "
            "clarification request, or request for guidance."
        ),
        "do_not_use_when": (
            "A standard review-and-rewrite workflow already satisfies the "
            "objective and no separate explanation is required."
        ),
    },
    
}


def _format_tool_descriptions() -> str:
    """
    Convert the tool catalogue into instructions for the LLM planner.
    """

    descriptions: list[str] = []

    for tool_name, details in ALLOWED_TOOLS.items():
        descriptions.append(
            f"""
Tool: {tool_name}
Purpose: {details["purpose"]}
Use when: {details["use_when"]}
Do not use when: {details["do_not_use_when"]}
""".strip()
        )

    return "\n\n".join(descriptions)


def create_plan(
    objective: str,
    model_name: str,
) -> dict[str, Any]:
    """
    Generate and validate an execution plan from the user's objective.

    Parameters
    ----------
    objective:
        The objective written by the user.

    model_name:
        The Ollama model used for planning.

    Returns
    -------
    dict[str, Any]
        A validated plan containing a goal and an ordered list of steps.

    Raises
    ------
    ValueError
        If the objective is empty or the generated plan is invalid.

    LLMServiceError
        If the language model request fails or does not return valid JSON.
    """

    if not isinstance(objective, str) or not objective.strip():
        raise ValueError("The user objective cannot be empty.")

    tool_descriptions = _format_tool_descriptions()

    planner_prompt = f"""
You are the planning component of an External Data AI Agent.

Your only responsibility is to create an efficient execution plan.
Do not answer the user's question.
Do not perform any tool operation.
Do not include tools that are unnecessary.

AVAILABLE TOOLS

{tool_descriptions}

PLANNING RULES

1. Use only the tools listed above.
2. Each tool may appear at most once.
3. The order of the steps must be logical.
4. review_submission, generate_improved_draft, and
   knowledge_assistant automatically retrieve supporting
   context when needed.
   Do not add a separate retrieval step.
5. review_submission must appear before
   generate_improved_draft when both tools are required.
6. knowledge_assistant should only be included for a genuine
   question, explanation, or clarification task.
7. Keep the plan as short as possible while still satisfying
   the objective.
8. Return JSON only. Do not use Markdown or code fences.

REQUIRED JSON FORMAT

{{
    "goal": "A concise description of the user's intended outcome",
    "steps": [
        {{
            "tool": "registered_tool_name",
            "reason": "A concise explanation of why this tool is required"
        }}
    ]
}}

USER OBJECTIVE

{objective.strip()}
""".strip()

    try:
        plan = generate_response(
            prompt=planner_prompt,
            model_name=model_name,
            temperature=0.0,
            expect_json=True,
        )
    except LLMServiceError:
        raise

    validate_plan(plan)

    return plan


def validate_plan(plan: Any) -> None:
    """
    Validate the structure and logical ordering of a generated plan.

    Parameters
    ----------
    plan:
        Parsed JSON returned by the language model.

    Raises
    ------
    ValueError
        If the plan is malformed or logically invalid.
    """

    if not isinstance(plan, dict):
        raise ValueError("The planner output must be a JSON object.")

    goal = plan.get("goal")

    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("The plan must contain a non-empty 'goal'.")

    steps = plan.get("steps")

    if not isinstance(steps, list) or not steps:
        raise ValueError(
            "The plan must contain a non-empty list of steps."
        )

    tool_names: list[str] = []

    for position, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            raise ValueError(
                f"Plan step {position} must be a JSON object."
            )

        tool_name = step.get("tool")
        reason = step.get("reason")

        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError(
                f"Plan step {position} must contain a valid tool name."
            )

        if tool_name not in ALLOWED_TOOLS:
            raise ValueError(
                f"Unknown tool in step {position}: {tool_name}"
            )

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                f"Plan step {position} must contain a non-empty reason."
            )

        tool_names.append(tool_name)

    if len(tool_names) != len(set(tool_names)):
        raise ValueError(
            "The execution plan cannot contain duplicate tools."
        )

    _validate_tool_order(tool_names)


def _validate_tool_order(tool_names: list[str]) -> None:
    """
    Validate dependencies and ordering between implemented tools.
    """

    def appears_before(first: str, second: str) -> bool:
        return tool_names.index(first) < tool_names.index(second)

    if (
        "review_submission" in tool_names
        and "generate_improved_draft" in tool_names
        and not appears_before(
            "review_submission",
            "generate_improved_draft",
        )
    ):
        raise ValueError(
            "'review_submission' must appear before "
            "'generate_improved_draft'."
        )