"""End-to-end RAG with the LMCache-inspired semantic cache.

Run with:  python examples/lmcache_rag_demo.py

Shows a cold query (full retrieval, populates the cache) followed by a paraphrased
repeat that is served from the cache, plus the running hit-rate statistics.
"""

from vecdb import Database, HashingEmbedder, SemanticChunker
from vecdb.cache import CachedRAG, SemanticCache

DOCS = [
    "LMCache stores and reuses the KV caches of reusable text across LLM serving "
    "instances, cutting time-to-first-token for long-context and RAG workloads. "
    "It keeps caches across a GPU, CPU and disk hierarchy.",
    "In retrieval-augmented generation you chunk documents, embed each chunk, and "
    "index the vectors. At query time you retrieve the closest chunks and feed them "
    "to the model as grounding context.",
    "Product quantization shrinks stored vectors by an order of magnitude by "
    "replacing sub-vectors with codebook ids, which is how a cache keeps a large "
    "working set in a small memory budget.",
]


def show(label, res):
    tag = "CACHE HIT " if res.cached else "retrieval "
    verify = " (verify-band)" if res.needs_verify else ""
    print(f"[{tag}{res.latency_ms:5.2f} ms{verify}] {label}")
    for h in res.hits[:2]:
        print(f"      - {h.text[:80]}...")


def main():
    emb = HashingEmbedder(dim=512)
    db = Database("./vecdb_data")
    col = db.create_collection("kb", embedder=emb)
    col.add_documents(DOCS, chunker=SemanticChunker(emb))

    cache = SemanticCache(embedder=emb, hit_threshold=0.9, max_entries=1000)
    rag = CachedRAG(col, cache=cache, embedder=emb, k=3)

    print("Cold queries (populate cache):")
    show("what does LMCache reuse across serving instances", rag.query("what does LMCache reuse across serving instances"))
    show("how do you shrink stored vectors in memory", rag.query("how do you shrink stored vectors in memory"))

    print("\nRepeat / paraphrase (served from cache):")
    show("what does LMCache reuse across serving instances  [exact repeat]",
         rag.query("what does LMCache reuse across serving instances"))
    show("how CAN you shrink stored vectors in memory       [word swap]",
         rag.query("how can you shrink stored vectors in memory"))

    s = cache.stats
    print(f"\nlookups={s.lookups}  hits={s.hits}  hit_rate={s.hit_rate:.0%}  "
          f"cached_entries={len(cache)}")
    print("(The offline hashing embedder matches near-lexical paraphrases; a "
          "trained\n sentence embedder widens this to true semantic paraphrases.)")
    import shutil
    shutil.rmtree("./vecdb_data", ignore_errors=True)


if __name__ == "__main__":
    main()
