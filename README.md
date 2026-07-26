# vecdb — a vector database, from scratch

A compact but complete **vector database and retrieval stack**, built from first
principles on nothing heavier than `numpy`. It exists to make the moving parts of
systems like **Pinecone, Milvus, Qdrant and Chroma** legible: how text is
*chunked*, how *embeddings* are stored and searched with an ANN index, and how
*semantic* (dense) and *lexical* (sparse) retrieval are fused into hybrid search.

Everything runs offline with zero model downloads, yet each component is a real,
tested implementation of the algorithm it names — not a toy.

On top of the database sits an **LMCache-inspired semantic cache** for RAG
(context/answer reuse, quantization, eviction, tiering) and a **diffusion-style
parallel generation prototype** — see
[Semantic cache & parallel generation](#semantic-cache--parallel-generation-lmcache-inspired)
and [`docs/architecture.md`](docs/architecture.md).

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
| `vecdb/index/hnsw_pq.py` | **HNSW-PQ**: product-quantized, memory-compressed HNSW |
| `vecdb/index/flat.py` | Exact brute-force index (ground truth / small collections) |
| `vecdb/rerank/` | ColBERT-style late-interaction (MaxSim) reranking |
| `vecdb/bm25.py` | BM25 sparse lexical index with an inverted index |
| `vecdb/fusion.py` | Reciprocal Rank Fusion (weighted) |
| `vecdb/database.py` | `Collection` / `Database`, hybrid query, persistence |
| `vecdb/store/` | Backend-agnostic `VectorStore` (built-in, PQ-compressed, optional ChromaDB) |
| `vecdb/cache/` | Semantic cache, quantization, eviction, tiering, adaptive gate, prefetch |
| `vecdb/parallel/` | Diffusion-style decoding + retrieval/generation pipeline |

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
pytest -q                              # 88 tests (+1 skipped without chromadb)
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

## Memory-compressed index & late-interaction reranking

The classic **cheap-recall-then-precise-rerank** pipeline, both from scratch:

- **`HNSWPQIndex`** — an HNSW graph whose nodes are product-quantization *codes*,
  not float32 vectors (FAISS's `HNSWPQ` idea). Query→node distance is asymmetric
  (ADC); node→node construction uses a precomputed symmetric distance table so
  building stays fast. **16–32× smaller** vector storage (375 KB → 12 KB for
  1500×64d), trading recall by code width `m` / `ef_search`.
- **`LateInteractionReranker`** — ColBERT-style MaxSim over per-token vectors,
  applied to the top-N candidates. Recovers exact-term precision that pooled
  vectors lose: on the benchmark, pooled retrieval ranks a long, diluted relevant
  passage first **0%** of the time vs **100%** after MaxSim reranking.

```python
from vecdb.index import HNSWPQIndex
from vecdb.rerank import rerank_hits

idx = HNSWPQIndex(dim=64, m=8)          # 32x smaller than float32 HNSW
idx.add_batch(ids, vectors)             # fits PQ codebooks on the first batch
candidates = idx.search(query_vec, k=50)          # cheap, compressed recall
top = rerank_hits(query_text, hits, embedder=emb) # precise MaxSim rerank
```

Run `python benchmarks/hnswpq_rerank_benchmark.py`.

## Semantic cache & parallel generation (LMCache-inspired)

[LMCache](https://github.com/lmcache/lmcache) caches transformer **KV tensors** so
an LLM can skip prefill for text it has already processed. That needs a GPU; the
RAG-facing analog built here caches **retrieved context and answers** keyed by
**query-embedding similarity**, so a RAG system can skip retrieval (and optionally
generation) for a query it has effectively already answered. It runs anywhere.

```python
from vecdb import Database, HashingEmbedder, SemanticChunker
from vecdb.cache import CachedRAG, SemanticCache

emb = HashingEmbedder(dim=512)
col = Database("./data").create_collection("kb", embedder=emb)
col.add_documents(docs, chunker=SemanticChunker(emb))

cache = SemanticCache(embedder=emb, hit_threshold=0.9, max_entries=10_000)
rag = CachedRAG(col, cache=cache)

rag.query("what is hybrid search")   # miss -> full retrieval, populates cache
rag.query("what is hybrid search")   # hit  -> ~3x faster, served from cache
```

The design targets four objectives (full write-up in [`docs/architecture.md`](docs/architecture.md)):

| Objective | Mechanism |
| --- | --- |
| **Latency** | a hit returns a stored payload, skipping ANN search + rerank (~3x/query) |
| **Accuracy** | `hit_threshold` gates reuse; a `verify_band` flags borderline hits to revalidate |
| **Stability** | deterministic thresholds + `ttl` staleness bounds |
| **Memory** | int8 (4×) & product quantization (16–32×), `SemanticDedup` eviction, hot/warm tiers |

Three of these are **self-optimising** (all opt-in, off by default):

- **`PQVectorStore`** — stores cache keys as product-quantization codes (ADC search) → **256× smaller** keys (512-d) at ~1.0 self-recall. `cache = SemanticCache(store=PQVectorStore(dim))`.
- **`AdaptiveGate`** — learns the hit-threshold online from a verification signal to hold a target precision (tightens on false hits, relaxes on correct ones).
- **`QueryPrefetcher`** — a Markov model over cache keys predicts the next query and `warm()`s it into the hot tier (~0.80 prediction precision on sessionised streams).

```python
from vecdb.cache import SemanticCache, AdaptiveGate, QueryPrefetcher
from vecdb.store import PQVectorStore
cache = SemanticCache(embedder=emb, store=PQVectorStore(emb.dim),
                      gate=AdaptiveGate(target_precision=0.95),
                      prefetcher=QueryPrefetcher())
```

**Pluggable store** — the cache runs on the built-in engine or on real ChromaDB
through one `VectorStore` interface:

```python
from vecdb.store import VecDBStore, get_chroma_store
store = VecDBStore(512)                       # built-in HNSW
store = get_chroma_store(512, "cache")        # pip install vecdb[chroma]
cache = SemanticCache(embedder=emb, store=store)
```

**Diffusion-style parallel generation (prototype).** A Nemotron/text-diffusion
throughput idea in miniature: autoregressive decoding has sequential depth `N`
(one token per step), while a diffusion decoder refines a block of `N` tokens over
`K ≪ N` parallel denoising iterations — depth `K`. A two-stage pipeline overlaps
context processing (retrieval) with generation, and the two effects compound. The
generators are *simulated* (deterministic; the point is the cost structure, not
the text):

```
config                       depth   tokens/sec
autoregressive, sequential      64          821
diffusion,     sequential        8        4,094   # 8x fewer steps
diffusion,     pipelined         8        6,538   # + overlap
```

Run it: `python examples/lmcache_rag_demo.py`,
`python examples/parallel_generation_demo.py`, and the benchmarks
`cache_latency_benchmark.py` / `quantization_memory_benchmark.py` /
`throughput_benchmark.py`.

> **Honest scope:** the semantic cache reuses retrieved context, not real KV
> tensors (`vecdb/cache/kv_design.md` maps the KV path); the diffusion generator is
> a simulation, not a trained model; the offline hashing embedder matches
> near-lexical paraphrases (trained embedders widen this to true semantics).

### Running the *real* LMCache on GPU

The CPU cache above is LMCache-*inspired*. To use the genuine
[LMCache](https://github.com/lmcache/lmcache) KV cache, `vecdb/integrations/`
provides an optional adapter that wires this repo's retrieval into a **vLLM**
engine with LMCache's KV connector enabled — so two layers stack: the CPU
`SemanticCache` (L0: skip retrieval+generation on a near-duplicate query) in front
of LMCache's KV reuse (L1/L2: reuse the KV of shared context chunks, cutting TTFT).

```python
from vecdb.integrations import LMCachevLLMEngine, RAGKVServer   # pip install vecdb[serving]
from vecdb.cache import SemanticCache

engine = LMCachevLLMEngine(model="Qwen/Qwen2.5-1.5B-Instruct", chunk_size=256)
server = RAGKVServer(col, engine, semantic_cache=SemanticCache(embedder=emb))
print(server.answer("how does LMCache reduce TTFT?").answer)
```

It imports `vllm`/`lmcache` lazily (safe to import on CPU) and needs a CUDA GPU.
Ready-to-run notebooks (pinned to `vllm==0.24.0` + `lmcache==0.5.1`) install the
stack, build the corpus, start the real engine (Qwen2.5-1.5B fits a free T4), and
measure cold-vs-warm KV reuse:

| Notebook | Launch |
| --- | --- |
| [`lmcache_vllm_colab.ipynb`](notebooks/lmcache_vllm_colab.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aabhimittal/vector-DB-arch/blob/claude/vector-database-architecture-0mfl5o/notebooks/lmcache_vllm_colab.ipynb) |
| [`lmcache_vllm_kaggle.ipynb`](notebooks/lmcache_vllm_kaggle.ipynb) | [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/kernels/welcome?src=https://github.com/aabhimittal/vector-DB-arch/blob/claude/vector-database-architecture-0mfl5o/notebooks/lmcache_vllm_kaggle.ipynb) |

(After this branch merges, update the badge links' `blob/claude/...` path to `blob/main`.)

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
