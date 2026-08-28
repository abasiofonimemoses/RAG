from rag_milvus import retrieve_chunks, format_retrieved_context


def get_rag_context(query: str, use_rag: bool, top_k: int):
    if not use_rag:
        return [], "No retrieved context used."

    try:
        chunks = retrieve_chunks(query, top_k=top_k)
        context = format_retrieved_context(chunks)
        return chunks, context
    except Exception as e:
        return [], f"No retrieved context available because retrieval failed: {e}"