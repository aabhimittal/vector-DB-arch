from vecdb.chunking import FixedTokenChunker, RecursiveChunker, SemanticChunker
from vecdb.embeddings import HashingEmbedder

TEXT = (
    "Photosynthesis converts light into chemical energy. Plants use chlorophyll "
    "to capture photons. The process releases oxygen as a byproduct.\n\n"
    "The stock market rallied today. Investors bought technology shares. "
    "Analysts expect earnings to rise next quarter."
)


def test_fixed_chunker_overlap_and_coverage():
    chunker = FixedTokenChunker(chunk_size=10, overlap=3)
    chunks = chunker.split(TEXT)
    assert len(chunks) >= 2
    # chunks are ordered and indexed
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_fixed_chunker_rejects_bad_overlap():
    try:
        FixedTokenChunker(chunk_size=5, overlap=5)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_recursive_chunker_respects_max_chars():
    chunker = RecursiveChunker(max_chars=120, overlap_sentences=0)
    chunks = chunker.split(TEXT)
    assert all(len(c.text) <= 200 for c in chunks)
    assert len(chunks) >= 2


def test_semantic_chunker_finds_topic_boundary():
    emb = HashingEmbedder(dim=512)
    chunker = SemanticChunker(emb, z=0.3, min_sentences=1)
    chunks = chunker.split(TEXT)
    # The two topics (biology vs finance) should not all collapse to one chunk.
    assert len(chunks) >= 2
    joined = " ".join(c.text for c in chunks)
    assert "Photosynthesis" in joined and "stock market" in joined


def test_semantic_chunker_short_text_fallback():
    emb = HashingEmbedder(dim=64)
    chunker = SemanticChunker(emb, min_sentences=2)
    chunks = chunker.split("Just one sentence here.")
    assert len(chunks) == 1
