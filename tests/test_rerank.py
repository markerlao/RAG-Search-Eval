from rag.chunking import Chunker
from rag.evaluate import Evaluator
from rag.index import Retriever, build_index
from rag.rerank import RerankingRetriever


def stub_result(pid, text):
    return (pid, 0.5, {"title": "T", "text": text})


class StubRetriever:
    def __init__(self, results):
        self.results = results
        self.asked_k = None

    def search(self, question, k):
        self.asked_k = k
        return self.results[:k]


RESULTS = [
    stub_result("a", "nothing in common"),
    stub_result("b", "a red fox"),
    stub_result("c", "the quick red fox jumps"),
    stub_result("d", "also unrelated"),
]


def test_score(fake_reranker):
    scores = fake_reranker.score("red fox", ["a red hen", "Red fox!", "cow"])
    assert scores == [1.0, 2.0, 0.0]
    assert all(type(score) is float for score in scores)
    assert fake_reranker.model.last_pairs == [
        ("red fox", "a red hen"),
        ("red fox", "Red fox!"),
        ("red fox", "cow"),
    ]


def test_score_empty(fake_reranker):
    assert fake_reranker.score("red fox", []) == []
    assert fake_reranker.model.calls == 0


def test_reorders_first_stage(fake_reranker):
    retriever = RerankingRetriever(StubRetriever(RESULTS), fake_reranker)
    results = retriever.search("quick red fox", k=3)
    assert [pid for pid, _, _ in results] == ["c", "b", "a"]
    # cross-encoder score, not the first-stage 0.5
    assert [score for _, score, _ in results] == [3.0, 2.0, 0.0]
    assert results[0][2] == RESULTS[2][2]


def test_ties_keep_first_stage_order(fake_reranker):
    retriever = RerankingRetriever(StubRetriever(RESULTS), fake_reranker)
    assert [pid for pid, _, _ in retriever.search("zebra", k=4)] == ["a", "b", "c", "d"]


def test_candidate_pool_size(fake_reranker):
    stub = StubRetriever(RESULTS)
    retriever = RerankingRetriever(stub, fake_reranker, candidates=3)
    assert len(retriever.search("fox", k=1)) == 1
    assert stub.asked_k == 3
    assert len(retriever.search("fox", k=4)) == 4
    assert stub.asked_k == 4


def test_end_to_end(passages, fake_embedder, fake_reranker):
    index, _ = build_index(passages, Chunker(max_words=10, overlap=2), fake_embedder)
    retriever = RerankingRetriever(Retriever(index, fake_embedder), fake_reranker)
    questions = [
        {"id": "q1", "question": "Which way does a bishop move on the board?", "passage_id": "p1"},
        {"id": "q2", "question": "Penguins in Antarctica", "passage_id": "p3"},
    ]
    for question in questions:
        question["title"] = "T"
    rows = Evaluator(retriever, k_values=(1, 3)).run(questions)
    expected = {"question_id", "first_relevant_rank", "recall@1", "recall@3", "rr@10", "latency_ms"}
    assert all(expected <= set(row) for row in rows)
    assert [row["first_relevant_rank"] for row in rows] == [1, 1]
