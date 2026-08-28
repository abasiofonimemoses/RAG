import time
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer

from chunking import chunk_document

DOCS_DIR = Path("rag_docs")
INDEX_DIR = Path("rag_index")
INDEX_DIR.mkdir(exist_ok=True)

MILVUS_DB_PATH = str(INDEX_DIR / "milvus_lite.db")
COLLECTION_NAME = "lnds_guidance_chunks"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents() -> List[Dict[str, Any]]:
    records = []

    for file_path in sorted(DOCS_DIR.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")

        category = file_path.stem
        chunks = chunk_document(file_path.name, text)

        print(
            f"{file_path.name}: "
            f"{len(chunks)} semantic chunks"
        )

        for idx, chunk in enumerate(chunks):
            records.append({
                "id": len(records),
                "text": chunk,
                "source": file_path.name,
                "category": category,
                "chunk_id": idx
            })

    return records


def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def build_milvus_index():
    print("Loading documents...")
    records = load_documents()

    if not records:
        raise ValueError("No .txt files found in rag_docs/")

    texts = [record["text"] for record in records]

    print(f"Loaded {len(records)} chunks.")
    print("Loading embedding model...")
    model = get_embedding_model()

    print("Generating embeddings...")
    start = time.perf_counter()
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    end = time.perf_counter()

    embeddings = embeddings.astype(np.float32)
    vector_dim = embeddings.shape[1]
    embedding_runtime = end - start

    print("Connecting to Milvus Lite...")
    client = MilvusClient(uri=MILVUS_DB_PATH)

    if client.has_collection(COLLECTION_NAME):
        print("Dropping existing collection...")
        client.drop_collection(COLLECTION_NAME)

    print("Creating collection...")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        dimension=vector_dim,
        metric_type="COSINE"
    )

    data = []

    for record, vector in zip(records, embeddings):
        data.append({
            "id": record["id"],
            "vector": vector.tolist(),
            "text": record["text"],
            "source": record["source"],
            "category": record["category"],
            "chunk_id": record["chunk_id"]
        })

    print("Inserting vectors into Milvus...")
    client.insert(
        collection_name=COLLECTION_NAME,
        data=data
    )

    avg_embedding_runtime = embedding_runtime / len(records)

    print("\nMilvus RAG index created successfully.")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Vector size: {vector_dim}")
    print(f"Total vectors generated: {len(records)}")
    print(f"Total embedding runtime: {embedding_runtime:.3f} seconds")
    print(f"Average embedding runtime: {avg_embedding_runtime:.3f} seconds")


def retrieve_chunks(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    model = get_embedding_model()
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype(np.float32)

    client = MilvusClient(uri=MILVUS_DB_PATH)

    client.load_collection(COLLECTION_NAME)

    results = client.search(
        collection_name=COLLECTION_NAME,
        data=query_embedding.tolist(),
        limit=top_k,
        output_fields=["text", "source", "category", "chunk_id"]
    )

    retrieved = []

    for hit in results[0]:
        entity = hit["entity"]

        retrieved.append({
            "score": float(hit["distance"]),
            "text": entity["text"],
            "source": entity["source"],
            "category": entity["category"],
            "chunk_id": entity["chunk_id"]
        })

    # COSINE similarity: higher score means greater similarity.
    retrieved.sort(
        key=lambda chunk: chunk["score"],
        reverse=True
    )

    return retrieved

def format_retrieved_context(chunks: List[Dict[str, Any]]) -> str:
    if not chunks:
        return "No retrieved context available."

    context = ""

    for i, chunk in enumerate(chunks, start=1):
        context += f"""
[Retrieved chunk {i}]
Source: {chunk['source']}
Category: {chunk['category']}
Chunk ID: {chunk['chunk_id']}
Similarity score: {chunk['score']}

{chunk['text']}
"""

    return context


if __name__ == "__main__":
    build_milvus_index()