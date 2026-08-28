"""
review_tool.py

Implements the review_submission tool used by the AI agent.
"""

from agents.agent_state import AgentState
from prompts.review_helpers import get_section_retrieval_focus
from prompts.review_prompt import build_review_prompt
from services.llm_service import generate_response
from services.retrieval_service import get_rag_context
from tools.base_tool import BaseTool


class ReviewTool(BaseTool):
    """
    Reviews an applicant's external data submission.
    """

    name = "review_submission"

    description = (
        "Review an applicant submission for completeness, "
        "variable inventory quality, and template compliance."
    )

    def execute(self, state: AgentState) -> None:
        """
        Execute the review workflow and update the agent state.
        """

        review_inputs = state.recall("review_inputs", {})

        applicant_description = review_inputs.get(
            "applicant_description",
            state.submission,
        )
        purpose_of_use = review_inputs.get("purpose_of_use", "")
        variable_inventory = review_inputs.get("variable_inventory", "")
        metadata = review_inputs.get("metadata", "")
        template_guidance = review_inputs.get("template_guidance", "")
        param_text = review_inputs.get("param_text", "")

        if not applicant_description.strip():
            raise ValueError(
                "Applicant description is required for review."
            )

        if not variable_inventory.strip():
            raise ValueError(
                "Variable inventory is required for review."
            )

        if not state.model_name.strip():
            raise ValueError(
                "A model name is required for review."
            )

        section_retrieval_focus = get_section_retrieval_focus(
            state.selected_section
        )

        retrieval_query = f"""
Review mode: {state.review_mode}
Review scope: {state.selected_section}
Retrieval focus: {section_retrieval_focus}

Applicant description:
{applicant_description}

Purpose for using the external data:
{purpose_of_use}

Variable inventory:
{variable_inventory}

Metadata:
{metadata}
""".strip()

        try:
            retrieved_chunks, retrieved_context = get_rag_context(
                query=retrieval_query,
                use_rag=state.use_rag,
                top_k=state.top_k,
            )

            prompt = build_review_prompt(
                template_guidance=template_guidance,
                param_text=param_text,
                retrieved_context=retrieved_context,
                applicant_description=applicant_description,
                purpose_of_use=purpose_of_use,
                variable_inventory=variable_inventory,
                metadata=metadata,
                selected_section=state.selected_section,
                review_mode=state.review_mode,
            )

            answer = generate_response(
                prompt=prompt,
                model_name=state.model_name,
            )

            state.retrieved_chunks = retrieved_chunks
            state.retrieved_context = retrieved_context
            state.review_result = answer

            state.remember("review_prompt", prompt)

            state.add_completed_step(self.name)
            state.add_tool_execution(
                tool_name=self.name,
                status="success",
                message="Applicant submission reviewed successfully.",
            )

        except Exception as exc:
            state.add_tool_execution(
                tool_name=self.name,
                status="failed",
                message=str(exc),
            )
            raise