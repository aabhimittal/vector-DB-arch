"""A minimal Retrieval-Augmented Generation (RAG) retrieval pipeline.

This shows the *retrieval* half of RAG end to end: ingest documents, chunk them
adaptively, index them, and assemble a grounded context block for a given
question. Plugging the context into an LLM prompt is left to the caller.

Run with:  python examples/rag_demo.py
"""

from vecdb import Database, HashingEmbedder, SemanticChunker

KNOWLEDGE_BASE = [
    "Qdrant is an open-source vector database written in Rust. It stores vectors "
    "alongside JSON payloads and supports filtering by payload during search. "
    "Its ANN index is HNSW, and it offers scalar and product quantization to "
    "shrink memory footprint.\n\n"
    "Filtering in Qdrant is integrated into the HNSW traversal so that filtered "
    "search stays fast instead of scanning every candidate after the fact.",
    "Chroma is an embedding database aimed at prototyping RAG applications. It has "
    "a Python-first API, runs in-process or as a server, and persists collections "
    "to disk. It is popular for local development because of its low setup cost.",
    "A good chunking strategy keeps each chunk about one idea. Overlap between "
    "chunks preserves context that would otherwise be cut mid-thought. Semantic "
    "chunking places boundaries where the topic actually shifts rather than at a "
    "fixed token count.",
]


def build_context(question: str, col, k: int = 3) -> str:
    hits = col.query(question, k=k, mode="hybrid")
    lines = []
    for i, hit in enumerate(hits, 1):
        lines.append(f"[{i}] (source={hit.document_id}, score={hit.score:.3f})\n{hit.text}")
    return "\n\n".join(lines)


def main() -> None:
    embedder = HashingEmbedder(dim=512)
    db = Database("./vecdb_data")
    col = db.create_collection("kb", embedder=embedder)
    col.add_documents(KNOWLEDGE_BASE, chunker=SemanticChunker(embedder))

    question = "which vector database is best for local prototyping?"
    context = build_context(question, col)

    print(f"Question: {question}\n")
    print("Retrieved context to ground the answer:\n")
    print(context)
    print("\n--- prompt you would send to an LLM ---")
    print(
        "Answer the question using ONLY the context below.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


if __name__ == "__main__":
    main()
