
import streamlit as st

from services.llm_service import call_llm

from services.experiment_service import save_experiment_result

from services.retrieval_service import get_rag_context

from prompts.template_helpers import (
    build_param_text,
    build_template_guidance,
    get_external_sheet,
    load_template,
)

from prompts.review_helpers import (
    get_review_mode_instructions,
    get_section_instructions,
    get_section_retrieval_focus,
)

from prompts.review_prompt import build_review_prompt

from prompts.draft_prompt import build_improvement_prompt

from prompts.chat_prompt import build_chat_prompt

from agents.assistant_agent import AssistantAgent
from agents.agent_state import AgentState

st.set_page_config(
    page_title="UC-02L External Data Review Assistant",
    layout="wide"
)

OLLAMA_URL = "http://localhost:11508/api/generate"
DEFAULT_MODEL = "qwen2.5:14b"

def show_retrieved_chunks(chunks):
    if not chunks:
        st.info("No retrieved chunks to display.")
        return

    with st.expander("View retrieved chunks used by the model", expanded=False):
        for i, chunk in enumerate(chunks, start=1):
            st.markdown(f"### Retrieved chunk {i}")
            st.write(f"**Source:** {chunk.get('source', 'N/A')}")
            st.write(f"**Category:** {chunk.get('category', 'N/A')}")
            st.write(f"**Chunk ID:** {chunk.get('chunk_id', 'N/A')}")
            st.write(f"**Similarity score:** {chunk.get('score', 'N/A')}")
            st.write(chunk.get("text", ""))


template = load_template()
external_sheet = get_external_sheet(template)
parameters = template.get("parameters", {})

st.title("UC-02L External Data Review Assistant")
st.caption(
    "LNDS-focused assistant for reviewing applicant-submitted external data descriptions "
    "using template guidance and optional Milvus-based RAG context."
)

st.sidebar.header("Configuration")

AVAILABLE_MODELS = [
    "qwen2.5:14b",
    "mistral:latest",
    "llama3.2:latest",
    "Custom..."
]

selected_model = st.sidebar.selectbox(
    "Model",
    AVAILABLE_MODELS,
    index=0
)

if selected_model == "Custom...":
    model_name = st.sidebar.text_input(
        "Enter Ollama model name",
        value="qwen2.5:14b"
    )
else:
    model_name = selected_model
use_rag = st.sidebar.checkbox("Use RAG context", value=True)

interaction_mode = st.sidebar.radio(
    "Interaction mode",
    [
        "Manual Workflow",
        "AI Agent"
    ],
    index=0
)

top_k = st.sidebar.number_input(
    "Retrieved chunks",
    min_value=1,
    max_value=20,
    value=5
)

section_names = ["All External Data sections"] + [
    section.get("section", "Unnamed section")
    for section in external_sheet.get("sections", [])
]

selected_section = st.sidebar.selectbox("Review scope", section_names)

review_mode = st.sidebar.selectbox(
    "Review mode",
    [
        "Completeness review",
        "Variable inventory review",
        "Template compliance review"
    ]
)

template_guidance = build_template_guidance(external_sheet, selected_section)
param_text = build_param_text(parameters)

with st.expander("View selected template guidance"):
    st.text(template_guidance)

with st.expander("View relevant PARAM values"):
    st.text(param_text)

if interaction_mode == "Manual Workflow":

    review_tab, chat_tab = st.tabs(
        [
            "Review applicant submission",
            "Ask guidance question"
        ]
    )

    with review_tab:
        st.markdown("## Applicant submission")

        evaluation_mode = st.checkbox(
            "Benchmark / Evaluation Mode",
            value=False,
            help="Use this only when running mentor scenarios for evaluation."
        )

        scenario_id = ""
        scenario_name = ""

        if evaluation_mode:
            col_s1, col_s2 = st.columns(2)

            with col_s1:
                scenario_id = st.text_input(
                    "Scenario ID",
                    placeholder="Example: S1"
                )

            with col_s2:
                scenario_name = st.text_input(
                    "Scenario Name",
                    placeholder="Example: Missing field detection"
                )

        applicant_description = st.text_area(
            "External data description submitted by applicant",
            height=180
        )

        purpose_of_use = st.text_area(
        "Purpose for using the external data",
        height=140,
        placeholder=(
            "Explain why the data is needed, what research or analysis it will support, "
            "and how it will be used within the secure environment."
        )
    )

        variable_inventory = st.text_area(
            "Variable inventory / data dictionary submitted by applicant (Required)",
            height=220,
            help="The reviewer cannot assess classifications, identifiers or protection measures without a variable inventory."
        )

        metadata = st.text_area(
            "Additional metadata supplied by applicant",
            height=140
        )

        col1, col2 = st.columns(2)

        with col1:
            review_button = st.button("Review submission")

        with col2:
            improve_button = st.button("Generate improved draft")

        if review_button:
            if not variable_inventory.strip():
                st.error(
                    """
                    Variable Inventory / Data Dictionary is required.

                    The reviewer analyses variable classifications, identifiers,
                    protection techniques and disclosure risks. Without a variable
                    inventory, the review cannot be performed.
                    """
                )
            else:
                section_retrieval_focus = get_section_retrieval_focus(selected_section)

                retrieval_query = f"""
                Review mode: {review_mode}
                Review scope: {selected_section}
                Retrieval focus: {section_retrieval_focus}

                Applicant description:
                {applicant_description}

                Purpose for using the external data:
                {purpose_of_use}

                Variable inventory:
                {variable_inventory}

                Metadata:
                {metadata}
                """

                with st.spinner("Retrieving guidance and reviewing applicant submission..."):
                    retrieved_chunks, retrieved_context = get_rag_context(
                        query=retrieval_query,
                        use_rag=use_rag,
                        top_k=top_k
                    )

                    prompt = build_review_prompt(
                        template_guidance=template_guidance,
                        param_text=param_text,
                        retrieved_context=retrieved_context,
                        applicant_description=applicant_description,
                        purpose_of_use=purpose_of_use,
                        variable_inventory=variable_inventory,
                        metadata=metadata,
                        selected_section=selected_section,
                        review_mode=review_mode
                    )

                    answer = call_llm(prompt, model_name=model_name)

                st.markdown("## Review output")
                st.write(answer)

                saved_path = save_experiment_result(
                    scenario_id=scenario_id,
                    scenario_name=scenario_name,
                    action_type="review_submission",
                    model_name=model_name,
                    review_scope=selected_section,
                    review_mode=review_mode,
                    use_rag=use_rag,
                    top_k=top_k,
                    applicant_description=applicant_description,
                    purpose_of_use=purpose_of_use,
                    variable_inventory=variable_inventory,
                    metadata=metadata,
                    user_question="",
                    prompt=prompt,
                    answer=answer,
                    retrieved_chunks=retrieved_chunks
                )

                st.success(f"Saved to: {saved_path}")
                show_retrieved_chunks(retrieved_chunks)

        if improve_button:
            if not variable_inventory.strip():
                st.error(
                    """
                    Variable Inventory / Data Dictionary is required.

                    The reviewer needs the variable inventory to generate an improved draft.

                    Without the variables, classifications, identifiers and protection
                    recommendations cannot be assessed reliably.
                    """
                )
                st.stop()

            section_retrieval_focus = get_section_retrieval_focus(selected_section)

            retrieval_query = f"""
            Improve external data description.

            Selected section:
            {selected_section}
            Retrieval focus: {section_retrieval_focus}

            Applicant description:
            {applicant_description}

            Purpose for using the external data:
            {purpose_of_use}

            Variable inventory:
            {variable_inventory}

            Metadata:
            {metadata}
            """

            with st.spinner("Retrieving guidance and generating improved draft..."):
                retrieved_chunks, retrieved_context = get_rag_context(
                    query=retrieval_query,
                    use_rag=use_rag,
                    top_k=top_k
                )

                prompt = build_improvement_prompt(
                    template_guidance=template_guidance,
                    param_text=param_text,
                    retrieved_context=retrieved_context,
                    applicant_description=applicant_description,
                    purpose_of_use=purpose_of_use,
                    variable_inventory=variable_inventory,
                    metadata=metadata,
                    selected_section=selected_section
                )

                answer = call_llm(prompt, model_name=model_name)

            st.markdown("## Improved draft")
            st.write(answer)

            saved_path = save_experiment_result(
                scenario_id=scenario_id,
                scenario_name=scenario_name,
                action_type="generate_improved_draft",
                model_name=model_name,
                review_scope=selected_section,
                review_mode=review_mode,
                use_rag=use_rag,
                top_k=top_k,
                applicant_description=applicant_description,
                purpose_of_use=purpose_of_use,
                variable_inventory=variable_inventory,
                metadata=metadata,
                user_question="",
                prompt=prompt,
                answer=answer,
                retrieved_chunks=retrieved_chunks
            )

            st.success(f"Saved to: {saved_path}")
            show_retrieved_chunks(retrieved_chunks)


        

    with chat_tab:
        st.markdown("## Ask a guidance question")

        user_question = st.text_area(
            "Ask a question about external data description, de-identification, pseudonymisation, anonymisation, or template completion",
            height=140
        )

        ask_button = st.button("Ask question")

        if ask_button:
            if not user_question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Retrieving guidance and answering question..."):
                    retrieved_chunks, retrieved_context = get_rag_context(
                        query=user_question,
                        use_rag=use_rag,
                        top_k=top_k
                    )

                    prompt = build_chat_prompt(
                        user_question=user_question,
                        template_guidance=template_guidance,
                        param_text=param_text,
                        retrieved_context=retrieved_context
                    )

                    answer = call_llm(prompt, model_name=model_name)

                st.markdown("## Answer")
                st.write(answer)

                saved_path = save_experiment_result(
                    scenario_id="",
                    scenario_name="",
                    action_type="ask_guidance_question",
                    model_name=model_name,
                    review_scope=selected_section,
                    review_mode=review_mode,
                    use_rag=use_rag,
                    top_k=top_k,
                    applicant_description="",
                    purpose_of_use="",
                    variable_inventory="",
                    metadata="",
                    user_question=user_question,
                    prompt=prompt,
                    answer=answer,
                    retrieved_chunks=retrieved_chunks
                )

                st.success(f"Saved to: {saved_path}")
                show_retrieved_chunks(retrieved_chunks)


else:

    st.header("AI Agent")

    objective = st.text_area(
        "Describe what you want the AI Agent to do",
        height=120,
        placeholder=(
            "Example:\n"
            "Review this submission and generate an improved draft."
        )
    )

    applicant_description = st.text_area(
        "External data description submitted by applicant",
        height=180
    )

    purpose_of_use = st.text_area(
        "Purpose for using the external data",
        height=140
    )

    variable_inventory = st.text_area(
        "Variable inventory / data dictionary submitted by applicant",
        height=220
    )

    metadata = st.text_area(
        "Additional metadata supplied by applicant",
        height=140
    )

    run_agent = st.button("Run AI Agent")

    if run_agent:

        with st.spinner("AI Agent is thinking..."):

            state = AgentState()

            state.objective = objective

            state.model_name = model_name
            state.use_rag = use_rag
            state.top_k = top_k
            state.selected_section = selected_section
            state.review_mode = review_mode

            state.remember(
                "review_inputs",
                {
                    "applicant_description": applicant_description,
                    "purpose_of_use": purpose_of_use,
                    "variable_inventory": variable_inventory,
                    "metadata": metadata,
                    "template_guidance": template_guidance,
                    "param_text": param_text,
                },
            )

            agent = AssistantAgent()

            state = agent.run(state)

        st.success("AI Agent completed.")

        if state.review_result:
            st.subheader("Review")
            st.write(state.review_result)

        if state.improved_draft:
            st.subheader("Improved Draft")
            st.write(state.improved_draft)

        if state.final_response:
            st.subheader("Final Response")
            st.write(state.final_response)