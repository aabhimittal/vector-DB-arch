# From semantic cache to real KV cache — design notes

The `SemanticCache` in this package reuses **retrieved context / answers**. This
note sketches what it would take to reuse **transformer KV tensors** the way the
real LMCache does, on the same interfaces, so the semantic cache can be read as
the CPU-only front half of a full KV cache.

## What changes

1. **Payload.** Today a cache entry's payload is a list of `QueryHit`s. For a KV
   cache it becomes the per-layer key/value tensors for a text span:
   `kv[layer] -> (K: [n_tokens, n_kv_heads, head_dim], V: ...)`. The `TieredStore`
   already stores opaque payloads; it would hold serialized/pinned KV blocks
   instead, with the warm tier writing tensors to disk (or NVMe) rather than pickle.

2. **Key.** LMCache keys on *content* (a rolling hash over token ids of the span),
   not on a fuzzy embedding, because KV tensors are only valid for the exact tokens
   (and, for non-prefix reuse, the exact position-handling that CacheBlend
   corrects). `ChunkArtifactCache` already models content-addressed reuse; its
   `extra` dict is the slot for a chunk's KV block.

3. **Granularity.** KV reuse is per **paged block** (e.g. vLLM's 16-token pages),
   not per whole query. The store would key on `(block_hash)` and assemble a
   request's KV from a mix of cached and freshly-computed blocks.

4. **Correctness of non-prefix reuse.** Concatenating KV from independently-prefilled
   chunks is not exact — attention across chunk boundaries was never computed.
   LMCache's CacheBlend recomputes a small fraction of attention to repair this.
   That selective recompute is the piece with no CPU-only analog here and would be
   the main new component.

## What stays

- The `VectorStore`-backed **semantic index** stays as the *fuzzy front door*: an
  embedding lookup decides *which* cached KV blocks are worth attempting to reuse,
  before the exact content-hash check. This two-stage (semantic shortlist → exact
  key) design is exactly how the current `SemanticCache.get` → `ChunkArtifactCache`
  split is structured.
- **Eviction** (`LRU`/`LFU`/`SemanticDedup`) and **tiering** (hot/warm) are
  policy-identical; only the byte accounting changes (KV blocks are large, so the
  `max_bytes` budget and quantization matter more).
- **Quantization**: LMCache and vLLM also quantize KV (e.g. FP8); the
  `ScalarQuantizer` here is the same idea applied to cache keys.

## Integration surface

A real deployment would implement `VectorStore` over the serving engine's paged KV
allocator and register the cache as a vLLM connector, so `get`/`put` move KV
between GPU HBM, CPU DRAM and disk. The Python-level control flow — semantic
shortlist, exact-key verify, tiered fetch, eviction under budget — is what this
package prototypes on CPU.
