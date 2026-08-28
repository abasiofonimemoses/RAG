"""
knowledge_tool.py

Answers user questions about External Data using the existing chat prompt
and optional RAG retrieval.
"""

from tools.base_tool import BaseTool
from agents.agent_state import AgentState

from prompts.chat_prompt import build_chat_prompt
from services.llm_service import generate_response
from services.retrieval_service import get_rag_context


class KnowledgeTool(BaseTool):
    """
    Answers user questions using the External Data knowledge base.
    """

    name = "knowledge_assistant"

    description = (
        "Answer questions using the External Data knowledge base."
    )

    def execute(self, state: AgentState) -> None:
        """
        Generate an answer to the user's question.
        """

        user_question = state.objective

        if not user_question.strip():
            raise ValueError("The user question cannot be empty.")

        review_inputs = state.recall("review_inputs") or {}

        template_guidance = review_inputs.get(
            "template_guidance",
            "",
        )

        param_text = review_inputs.get(
            "param_text",
            "",
        )

        retrieved_chunks = []
        retrieved_context = ""

        if state.use_rag:

            retrieved_chunks, retrieved_context = get_rag_context(
                query=user_question,
                use_rag=True,
                top_k=state.top_k,
            )

        prompt = build_chat_prompt(
            user_question=user_question,
            template_guidance=template_guidance,
            param_text=param_text,
            retrieved_context=retrieved_context,
        )

        answer = generate_response(
            prompt=prompt,
            model_name=state.model_name,
            temperature=0.2,
        )

        state.retrieved_chunks = retrieved_chunks
        state.retrieved_context = retrieved_context

        # Store the response for later use
        state.final_response = answer

        state.remember(
            "knowledge_prompt",
            prompt,
        )

        state.add_completed_step(self.name)

        state.add_tool_execution(
            tool_name=self.name,
            status="success",
        )