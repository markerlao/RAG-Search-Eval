import re
import zlib

import numpy as np
import pytest

from rag.embed import Embedder
from rag.rerank import Reranker


class FakeModel:
    # tiny on purpose so truncation shows up in tests
    max_seq_length = 8

    def encode(self, texts, batch_size, normalize_embeddings, convert_to_numpy):
        vectors = np.zeros((len(texts), 64))
        for row, text in enumerate(texts):
            for word in re.split(r"[^a-z0-9]+", text.lower()):
                if word:
                    vectors[row, zlib.crc32(word.encode()) % 64] += 1
            norm = np.linalg.norm(vectors[row])
            if normalize_embeddings and norm > 0:
                vectors[row] /= norm
        return vectors

    def tokenizer(self, text):
        return {"input_ids": list(range(len(text.split())))}


@pytest.fixture
def fake_embedder():
    return Embedder(model=FakeModel())


class FakeCrossEncoder:
    def __init__(self):
        self.calls = 0
        self.last_pairs = None

    def predict(self, pairs):
        self.calls += 1
        self.last_pairs = pairs
        scores = []
        for question, text in pairs:
            question_words = set(re.split(r"[^a-z0-9]+", question.lower()))
            text_words = set(re.split(r"[^a-z0-9]+", text.lower()))
            scores.append(len((question_words & text_words) - {""}))
        return np.array(scores, dtype=np.float32)


@pytest.fixture
def fake_reranker():
    return Reranker(model=FakeCrossEncoder())


@pytest.fixture
def passages():
    return [
        {"id": "p0", "title": "Volcano", "text": "Lava erupts from the crater."},
        {"id": "p1", "title": "Chess", "text": "A bishop moves diagonally on the board."},
        {
            "id": "p2",
            "title": "Bread",
            "text": "Bakers knead dough with flour water yeast and salt, "
            "then let the loaf rise before baking it in a hot oven.",
        },
        {"id": "p3", "title": "Penguin", "text": "Penguins huddle together in Antarctica."},
    ]
