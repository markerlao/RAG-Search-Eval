import numpy as np

from rag.embed import DEFAULT_MODEL, chunk_text


def test_chunk_text():
    assert chunk_text({"title": "Normans", "text": "They came."}) == "Normans. They came."


def test_embed_shapes(fake_embedder):
    vectors = fake_embedder.embed(["a b", "c"])
    assert vectors.shape == (2, 64)
    assert vectors.dtype == np.float32
    assert fake_embedder.embed_query("a b").shape == (64,)
    assert fake_embedder.model_name == DEFAULT_MODEL


def test_count_truncated(fake_embedder):
    assert fake_embedder.count_truncated(["w " * 8, "w " * 9]) == 1
