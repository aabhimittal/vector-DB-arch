"""Quickstart: build a collection and run dense, sparse and hybrid search.

Run with:  python examples/quickstart.py
"""

from vecdb import Database, HashingEmbedder, SemanticChunker

DOCUMENTS = [
    "Pinecone is a fully managed vector database. It handles sharding, replication "
    "and scaling so teams can focus on their application. It exposes a simple upsert "
    "and query API over namespaces.\n\n"
    "Milvus is an open source vector database built for billion-scale similarity "
    "search. It separates storage from compute and supports many index types "
    "including IVF, HNSW and DiskANN.",
    "Retrieval augmented generation grounds a language model in your own documents. "
    "You chunk the documents, embed each chunk, and store the vectors. At query time "
    "you retrieve the most relevant chunks and paste them into the prompt.\n\n"
    "Choosing a chunking strategy matters: chunks that are too large mix topics and "
    "blur the embedding, while chunks that are too small lose the context needed to "
    "answer a question.",
    "HNSW builds a hierarchy of proximity graphs. The upper layers are sparse and let "
    "a search jump across the space quickly, while the dense bottom layer refines the "
    "result. Recall and speed trade off through the M and ef parameters.",
]


def main() -> None:
    db = Database("./vecdb_data")
    embedder = HashingEmbedder(dim=512)
    col = db.create_collection("handbook", embedder=embedder)

    # Adaptive semantic chunking splits each document at topic boundaries.
    n_chunks = col.add_documents(DOCUMENTS, chunker=SemanticChunker(embedder))
    print(f"Indexed {len(col)} chunks from {len(DOCUMENTS)} documents "
          f"({len(n_chunks)} records).\n")

    query = "how does approximate nearest neighbor search stay fast"
    for mode in ("dense", "sparse", "hybrid"):
        print(f"=== {mode.upper()} :: {query!r} ===")
        for rank, hit in enumerate(col.query(query, k=3, mode=mode), 1):
            preview = hit.text[:90].replace("\n", " ")
            print(f"  {rank}. [{hit.document_id}] score={hit.score:.4f}  {preview}...")
        print()

    db.save()
    print("Saved collection to ./vecdb_data")


if __name__ == "__main__":
    main()
