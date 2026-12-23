import numpy as np
import pytest

from rag.chunking import Chunker
from rag.embed import DEFAULT_MODEL, chunk_text
from rag.index import Retriever, VectorIndex, build_index


@pytest.fixture
def index():
    # two chunks of passage "a" score highest, rows 2 and 3 tie
    vectors = np.array([[0.8, 0.6], [1, 0], [0.6, 0.8], [0.6, 0.8], [0, 1]], dtype=np.float32)
    chunks = [{"id": f"c{i}", "passage_id": p} for i, p in enumerate("aabcd")]
    return VectorIndex(vectors, chunks)


QUERY = np.array([1, 0], dtype=np.float32)


@pytest.mark.parametrize(
    "k, expected",
    [(2, ["c1", "c0"]), (3, ["c1", "c0", "c2"]), (50, ["c1", "c0", "c2", "c3", "c4"])],
)
def test_top_chunks(index, k, expected):
    assert [chunk["id"] for chunk, _ in index.top_chunks(QUERY, k)] == expected


def test_top_passages_dedupes(index):
    results = index.top_passages(QUERY, 3)
    assert [pid for pid, _, _ in results] == ["a", "b", "c"]
    assert results[0][1] == 1.0
    assert results[0][2]["id"] == "c1"


def test_mismatched_lengths():
    with pytest.raises(ValueError):
        VectorIndex(np.zeros((2, 4), dtype=np.float32), [{}])


def test_save_load(index, tmp_path):
    meta = {"model": "m", "chunks": 5}
    index.save(tmp_path / "nested" / "index", meta)
    loaded, loaded_meta = VectorIndex.load(tmp_path / "nested" / "index")
    np.testing.assert_array_equal(loaded.vectors, index.vectors)
    assert loaded.vectors.dtype == np.float32
    assert loaded.chunks == index.chunks
    assert loaded_meta == meta


def test_build_index_stats(passages, fake_embedder):
    index, stats = build_index(passages, Chunker(max_words=10, overlap=2), fake_embedder)
    long_texts = [c for c in index.chunks if len(chunk_text(c).split()) > 8]
    assert stats["model"] == DEFAULT_MODEL
    assert (stats["max_words"], stats["overlap"]) == (10, 2)
    assert (stats["passages"], stats["chunks"], stats["dim"]) == (4, 6, 64)
    assert stats["truncated"] == len(long_texts) > 0
    assert stats["embed_seconds"] >= 0
    assert index.vectors.shape == (6, 64)


@pytest.mark.parametrize(
    "question, expected",
    [("Which way does a bishop move on the board?", "p1"), ("Penguins in Antarctica", "p3")],
)
def test_retriever(passages, fake_embedder, question, expected):
    index, _ = build_index(passages, Chunker(max_words=10, overlap=2), fake_embedder)
    retriever = Retriever(index, fake_embedder)
    assert retriever.search(question, k=2)[0][0] == expected
    assert retriever.search_chunks(question, k=1)[0][0]["passage_id"] == expected
