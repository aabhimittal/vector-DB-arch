# LMCache-inspired semantic cache + parallel generation

This document explains the caching layer and the parallel-generation prototype
added on top of `vecdb`, how they map to [LMCache](https://github.com/lmcache/lmcache)
and Nemotron/diffusion decoding, and — importantly — where the analogy stops.

## 1. What LMCache does, and what we adapt

The real LMCache is a serving-engine extension (vLLM) that caches the **KV
tensors** produced during prefill for any *reusable text*, across a GPU → CPU →
disk hierarchy, and injects them back so the model skips recomputation. Its win
is lower **time-to-first-token** and GPU-cycle savings, especially for
long-context RAG, and it reuses caches even for non-prefix text (CacheBlend).

Caching real KV tensors requires a running transformer on a GPU. This environment
has neither, so we build the **RAG-facing** analog that runs anywhere: instead of
caching KV tensors keyed by exact token spans, we cache **retrieved context and
answers** keyed by **query-embedding similarity**. The mechanisms line up
one-to-one:

| LMCache (KV, serving) | This repo (semantic, RAG) |
| --- | --- |
| Reuse KV of already-processed text | Reuse retrieved context / answer of an already-seen query |
| Exact token-span key | Fuzzy embedding-similarity key (`hit_threshold`) |
| GPU → CPU → disk tiers | Hot RAM → warm disk tiers (`cache/tiers.py`) |
| CacheBlend non-prefix chunk reuse | `ChunkArtifactCache` content-addressed chunk reuse |
| Evict KV blocks under memory pressure | Eviction policies + quantization (`cache/eviction.py`, `cache/quantization.py`) |
| Saves prefill compute → lower TTFT | Skips retrieval (+ optional generation) → lower query latency |

`cache/kv_design.md` sketches what it would take to cache *real* KV tensors on the
same infrastructure.

## 2. The four objectives → mechanisms

**Lower contextual-retrieval latency.** A `SemanticCache` hit returns a stored
payload and skips embedding search + rerank (and optionally generation). The
cache index is itself a `VectorStore`, so a lookup is a single ANN query. Measured
~3x per-query speedup on a hit (`benchmarks/cache_latency_benchmark.py`).

**Accuracy.** Reuse is gated by `hit_threshold`. An optional `verify_band` marks
lower-confidence hits (`needs_verify`) so the caller can revalidate instead of
trusting a borderline match — a knob to trade a little latency for correctness.

**Stability.** Thresholds are deterministic and `ttl` bounds staleness, so a stale
context cannot linger indefinitely and behaviour is reproducible run to run.

**Memory footprint.** Three independent levers:
- *Quantization* (`cache/quantization.py`): int8 scalar (4×, near-lossless) and
  product quantization (from-scratch k-means++ codebooks, 16–32× smaller).
- *Eviction* (`cache/eviction.py`): LRU / LFU / TTL plus a novel `SemanticDedup`
  that drops near-duplicate cached entries recency/frequency policies can't see.
- *Tiering* (`cache/tiers.py`): a bounded hot RAM tier spills cold payloads to a
  warm disk tier instead of discarding them.

## 2b. Three self-optimising cache features

Beyond the static mechanisms above, the cache carries three adaptive components,
each targeting one objective and wired into `SemanticCache` as optional pieces
(all off by default, so existing behaviour is unchanged):

**`PQVectorStore` — memory.** A `VectorStore` that keeps each cached-query key as
product-quantization *codes* instead of a float32 vector and searches them with
asymmetric distance (ADC). It trains its codebooks once ``train_size`` keys have
accumulated, then frees the originals. Measured **256× smaller** keys (512-d,
m=8) at ~1.0 self-recall on the benchmark. To make the win real end-to-end, an
eviction policy now declares `needs_vectors`; when it's `False` (LRU/LFU/TTL) the
cache no longer duplicates the full embedding inside each entry.

**`AdaptiveGate` — accuracy/stability.** The hit-threshold is not a constant to
guess but a value to *learn*. Each verified hit (the caller reports whether the
reused answer was actually correct) nudges the threshold to hold a target
precision: false hits tighten it, sustained correct hits relax it to win back
hit-rate. It converges from 0.80 toward the precision-holding threshold on the
benchmark (≈0.84 achieved vs 0.85 target). It's a proportional controller over an
EMA precision estimate — cheap, deterministic, bounded.

**`QueryPrefetcher` — latency/throughput.** RAG query streams are sessionised, so
the next query is often predictable. A first-order Markov model over cache keys
("after A, which key came next?") names the likely-next keys on each lookup, and
`SemanticCache.warm()` promotes them into the hot tier before they're asked for —
turning would-be cold (warm-tier/disk) hits into hot ones. ~0.80 prediction
precision on a sessionised stream in the benchmark.

`benchmarks/novel_features_benchmark.py` exercises all three.

## 2c. HNSW-PQ and late-interaction reranking

Two more features round out the retrieval quality/memory story; together they form
the classic **cheap-recall-then-precise-rerank** pipeline.

**`HNSWPQIndex` — a memory-compressed ANN index** (`vecdb/index/hnsw_pq.py`).
Where the semantic cache's `PQVectorStore` compresses *cache keys*, this
compresses the *index itself*: an HNSW graph whose nodes are product-quantization
codes instead of float32 vectors (FAISS's `HNSWPQ` idea). It inherits the graph
algorithm from `HNSWIndex` unchanged and only swaps how distance is computed:
**query→node** is asymmetric (ADC, query full precision vs coded node), while
**node→node** during construction uses a precomputed symmetric distance table
(`ProductQuantizer.symmetric_tables`) so building stays fast. It shrinks vector
storage 16-32× (e.g. 375 KB → 12 KB for 1500×64d) at a recall cost that the code
width `m` and `ef_search` trade off — recovered by a rerank stage.

**`LateInteractionReranker` — ColBERT-style MaxSim** (`vecdb/rerank/`). Single
pooled vectors blur *which* tokens matched, so a query for a rare identifier can
lose to a topically-similar passage. Late interaction represents query and
passage as *sets* of per-token vectors and scores them with MaxSim (each query
token takes its best-matching passage token; sum those). Applied as a reranking
stage over the top-N candidates it recovers exact-term precision: in the
benchmark, pooled retrieval puts the (long, diluted) relevant passage first 0% of
the time while MaxSim does 100%. `rerank_hits(query, hits)` reorders a retrieved
`QueryHit` list. It is the ColBERT *mechanism* on the pluggable embedder, not a
trained ColBERT checkpoint.

`benchmarks/hnswpq_rerank_benchmark.py` exercises both.

## 3. Store adapter: vecdb and ChromaDB

Everything talks to the `VectorStore` interface (`store/base.py`). `VecDBStore`
wraps this repo's HNSW/flat index; `ChromaStore` wraps the external `chromadb`
package (lazy import, `pip install vecdb[chroma]`). Scores are normalised to
similarities in both so the cache is backend-agnostic — swap one line to move the
cache from the built-in engine onto Chroma.

## 4. Nemotron / diffusion-style parallel generation (prototype)

Two independent, compounding throughput ideas, both **simulated** (no trained
weights — the point is the cost structure, not the text):

**Diffusion decoding (`parallel/diffusion.py`).** An autoregressive decoder emits
tokens one at a time: producing `N` tokens has sequential depth `N`. A diffusion
decoder starts from `N` masked positions and refines them *all in parallel* over
`K` denoising iterations (`K ≪ N`), so the sequential depth is `K`. Since latency
is driven by sequential depth, the modelled speedup is `N/K` (e.g. 64 tokens in 8
iterations = 8× fewer steps).

**Pipeline overlap (`parallel/pipeline.py`).** Context processing (cache lookup →
retrieval → assembly) and generation are different resources, so running them as a
two-stage pipeline lets request *N*'s generation overlap request *N+1*'s
retrieval. A stream is then bounded by the slower stage, not the sum. The two
effects stack: on the throughput benchmark, diffusion alone lifts ~820 → ~4,000
tok/s and pipelining lifts that to ~6,500 tok/s.

## 5. Honesty caveats

- The semantic cache reuses **retrieved context / answers**, not transformer KV
  tensors. It is LMCache-*inspired*, not a KV cache. See `cache/kv_design.md`.
- The diffusion/parallel generators are **deterministic simulations** to study the
  architecture and its cost structure; they do not produce meaningful text and are
  not a trained diffusion LM.
- The default `HashingEmbedder` is a lexical offline embedder: it matches
  near-lexical paraphrases. True semantic paraphrase hits need
  `SentenceTransformerEmbedder`. Both satisfy the same interface.
- Product-quantization recall is data-dependent; the reported numbers use
  clustered synthetic data as a stand-in for real (clustered) embeddings.
- `HNSWPQIndex` compounds two approximations (graph + quantization), so its
  recall@10 sits below an uncompressed HNSW; that is the intended memory trade,
  and the late-interaction reranker is the recovery stage.
- `LateInteractionReranker` implements ColBERT's MaxSim scoring on the offline
  embedder's per-token vectors; it is not a trained ColBERT model.
