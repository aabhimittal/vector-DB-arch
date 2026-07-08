# vecdb — a vector database, from scratch

A compact but complete **vector database and retrieval stack**, built from first
principles on nothing heavier than `numpy`. It exists to make the moving parts of
systems like **Pinecone, Milvus, Qdrant and Chroma** legible: how text is
*chunked*, how *embeddings* are stored and searched with an ANN index, and how
*semantic* (dense) and *lexical* (sparse) retrieval are fused into hybrid search.

Everything runs offline with zero model downloads, yet each component is a real,
tested implementation of the algorithm it names — not a toy.

```python
from vecdb import Database, HashingEmbedder, SemanticChunker

db = Database("./vecdb_data")
embedder = HashingEmbedder(dim=512)
col = db.create_collection("handbook", embedder=embedder)

# Adaptive semantic chunking splits documents at topic boundaries
col.add_documents(my_documents, chunker=SemanticChunker(embedder))

# Dense (vector), sparse (BM25) or hybrid (RRF-fused) retrieval
hits = col.query("how does approximate search stay fast?", k=5, mode="hybrid")
for h in hits:
    print(h.score, h.document_id, h.text[:80])

db.save()          # persists to ./vecdb_data
```

---

## What's novel here

Most "build a vector DB" projects stop at a brute-force cosine loop. This one
implements the parts that actually separate a production retrieval engine from a
`for` loop, and combines them in a way the reference tutorials don't:

1. **HNSW graph index, from scratch** (`vecdb/index/hnsw.py`) — the multi-layer
   Hierarchical Navigable Small World graph that powers Qdrant, Milvus, Weaviate
   and pgvector, including the paper's neighbour-selection *heuristic*, degree
   pruning, and tunable `M` / `ef_construction` / `ef_search`. Reaches **>0.90
   recall@10** against exact search while examining a fraction of the data.

2. **Adaptive semantic chunking** (`vecdb/chunking.py`) — instead of fixed-size
   windows, `SemanticChunker` embeds each sentence and cuts a new chunk wherever
   the running centroid *drifts* past a threshold **derived from the document's
   own distance distribution** (`μ + z·σ`). The boundary sensitivity adapts to a
   terse FAQ and a rambling essay without re-tuning a magic constant.

3. **Hybrid dense + sparse retrieval** (`vecdb/bm25.py`, `vecdb/fusion.py`) — a
   real BM25 inverted index fused with vector search via **Reciprocal Rank
   Fusion**, so exact terms (names, codes, rare words) and semantic matches both
   surface. This is the "hybrid search" every serious engine now ships.

4. **Pluggable everything** — the embedder, chunker and index are interfaces. The
   default `HashingEmbedder` is deterministic and offline (character-n-gram signed
   hashing); swap in `SentenceTransformerEmbedder` for trained semantic vectors
   with a one-line change and no other code touched.

---

## Architecture

```
                        ┌─────────────────────────────────────────┐
   raw documents ──────▶│  Chunker                                 │
                        │   FixedToken · Recursive · Semantic(new) │
                        └───────────────────┬─────────────────────┘
                                            │ chunks
                        ┌───────────────────▼─────────────────────┐
                        │  Embedder (pluggable)                    │
                        │   HashingEmbedder · SentenceTransformer  │
                        └───────┬───────────────────────┬─────────┘
                       vectors  │                       │ text
                        ┌───────▼────────┐     ┌────────▼─────────┐
                        │ Dense index    │     │ Sparse index     │
                        │  HNSW / Flat   │     │  BM25 (inverted) │
                        └───────┬────────┘     └────────┬─────────┘
                                │ ranked ids            │ ranked ids
                                └──────────┬────────────┘
                                ┌──────────▼───────────┐
                                │ Reciprocal Rank Fusion│  → QueryHit[]
                                └───────────────────────┘
     Collection / Database  ·  JSON + .npy persistence  ·  save() / load()
```

| Module | Responsibility |
| --- | --- |
| `vecdb/distance.py` | Cosine / dot / L2 metrics, normalisation |
| `vecdb/embeddings.py` | `Embedder` interface, offline hashing embedder, optional transformers |
| `vecdb/chunking.py` | Fixed, recursive, and adaptive **semantic** chunkers |
| `vecdb/index/hnsw.py` | **HNSW** graph index from scratch |
| `vecdb/index/flat.py` | Exact brute-force index (ground truth / small collections) |
| `vecdb/bm25.py` | BM25 sparse lexical index with an inverted index |
| `vecdb/fusion.py` | Reciprocal Rank Fusion (weighted) |
| `vecdb/database.py` | `Collection` / `Database`, hybrid query, persistence |

---

## Install

```bash
pip install -e .            # core (numpy only)
pip install -e ".[dev]"     # + pytest
pip install -e ".[transformers]"   # + sentence-transformers for real embeddings
```

Requires Python ≥ 3.10.

## Run it

```bash
python examples/quickstart.py          # dense vs sparse vs hybrid search
python benchmarks/recall_benchmark.py  # HNSW recall & selectivity vs brute force
pytest -q                              # 34 tests
```

### Using real semantic embeddings

```python
from vecdb import Database, SentenceTransformerEmbedder, SemanticChunker

embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")   # 384-dim
db = Database("./data")
col = db.create_collection("docs", embedder=embedder)
col.add_documents(docs, chunker=SemanticChunker(embedder))
col.query("...", mode="hybrid")
```

Nothing else changes — the collection, index and fusion are embedder-agnostic.

---

## Benchmark

`benchmarks/recall_benchmark.py` builds an HNSW index over synthetic data and
compares it to exact search:

```
dataset: 5000 vectors x 64 dims, 200 queries, k=10
recall@10               : 0.9045
HNSW comparisons/query  : 1,346  (26.9% of the dataset)
flat comparisons/query  : 5,000  (100.0% of the dataset)
```

HNSW recovers ~90% of the exact top-10 while touching ~27% of the vectors at this
size — and that fraction *shrinks toward the algorithm's logarithmic scaling as N
grows*. This reference implementation prioritises legible code over SIMD, so
wall-clock speedup over a vectorised NumPy scan only appears at large N; the
selectivity metric above is the honest, size-independent view of why the graph
index wins.

---

## Design notes

- **Why store unit vectors for cosine?** The HNSW graph normalises on insert so
  cosine distance collapses to `1 − dot`, turning every comparison into a single
  inner product.
- **Why signed hashing in the offline embedder?** Character n-grams give
  morphological overlap (`run`/`running`); random signs cancel hash collisions in
  expectation, so unrelated grams don't systematically inflate similarity.
- **Why RRF instead of score addition?** Dense distances and BM25 scores live on
  different, unnormalised scales. Fusing on *rank* is scale-free and robust.
- **Persistence** stores raw vectors (`.npy`) plus records/config (`.json`) and
  rebuilds the in-memory graph on load, keeping the index and data provably
  consistent.

## Roadmap

- Product-quantised storage for memory-bound collections
- Incremental deletes / tombstones in the HNSW graph
- On-disk memory-mapped vector store
- ColBERT-style late-interaction reranking of the fused candidate set

## License

MIT © 2026 Abhishek Mittal
