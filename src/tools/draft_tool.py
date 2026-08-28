"""
draft_tool.py

Generates an improved version of the user's submission based on the review
findings and any retrieved guidance.
"""

from tools.base_tool import BaseTool
from agents.agent_state import AgentState

from prompts.draft_prompt import build_improvement_prompt
from services.llm_service import generate_response
from services.retrieval_service import get_rag_context


class DraftTool(BaseTool):
    """
    Generates an improved draft of the applicant submission.
    """

    name = "generate_improved_draft"

    description = (
        "Generate an improved version of the applicant submission."
    )

    def execute(self, state: AgentState) -> None:
        """
        Generate an improved draft and store it in AgentState.
        """

        review_inputs = state.recall("review_inputs")

        if review_inputs is None:
            raise ValueError("Review inputs were not found in AgentState.")

        applicant_description = review_inputs.get(
            "applicant_description", ""
        )

        purpose_of_use = review_inputs.get(
            "purpose_of_use", ""
        )

        variable_inventory = review_inputs.get(
            "variable_inventory", ""
        )

        metadata = review_inputs.get(
            "metadata", ""
        )

        template_guidance = review_inputs.get(
            "template_guidance", ""
        )

        param_text = review_inputs.get(
            "param_text", ""
        )

        retrieval_query = " ".join(
            [
                applicant_description,
                purpose_of_use,
                variable_inventory,
                metadata,
            ]
        ).strip()

        retrieved_chunks = []
        retrieved_context = ""

        if state.use_rag:

            retrieved_chunks, retrieved_context = get_rag_context(
                query=retrieval_query,
                use_rag=True,
                top_k=state.top_k,
            )

        prompt = build_improvement_prompt(
            template_guidance=template_guidance,
            param_text=param_text,
            retrieved_context=retrieved_context,
            applicant_description=applicant_description,
            purpose_of_use=purpose_of_use,
            variable_inventory=variable_inventory,
            metadata=metadata,
            selected_section=state.selected_section,
        )
    

        improved_draft = generate_response(
            prompt=prompt,
            model_name=state.model_name,
            temperature=0.2,
        )

        state.retrieved_chunks = retrieved_chunks
        state.retrieved_context = retrieved_context

        state.improved_draft = improved_draft

        state.remember(
            "improvement_prompt",
            prompt,
        )

        state.add_completed_step(self.name)

        state.add_tool_execution(
            tool_name=self.name,
            status="success",
        )