import csv
import json

import pytest

from rag.chunking import Chunker
from rag.evaluate import (
    Evaluator,
    bootstrap_ci,
    load_hand_labels,
    recall_at_k,
    reciprocal_rank,
    write_results,
)
from rag.index import Retriever, build_index
from rag.labels import COLUMNS


class StubRetriever:
    def __init__(self, ranked):
        self.ranked = ranked
        self.calls = 0

    def search(self, question, k):
        self.calls += 1
        return [(pid, 0.5, {}) for pid in self.ranked[question][:k]]


QUESTIONS = [
    {"id": "q1", "question": "one", "passage_id": "a", "title": "T", "answers": []},
    {"id": "q2", "question": "two", "passage_id": "z", "title": "T", "answers": []},
]
RANKED = {"one": ["a", "b", "c"], "two": ["b", "c", "z"]}


@pytest.mark.parametrize("k, expected", [(1, 0.0), (2, 0.0), (3, 1.0)])
def test_recall_single(k, expected):
    assert recall_at_k(["a", "b", "c"], {"c"}, k) == expected


def test_recall_partial_and_empty():
    assert recall_at_k(["a", "b", "c"], {"a", "x"}, 3) == 0.5
    assert recall_at_k(["a"], set(), 1) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], {"b", "c"}, 10) == 0.5
    assert reciprocal_rank(["a", "b", "c"], {"c"}, 2) == 0.0


def test_bootstrap_ci():
    assert bootstrap_ci([1, 1, 1]) == {"mean": 1.0, "low": 1.0, "high": 1.0}
    ci = bootstrap_ci([0, 1] * 20)
    assert ci["mean"] == 0.5
    assert ci["low"] <= ci["mean"] <= ci["high"]
    assert bootstrap_ci([0, 1] * 20) == ci
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_load_hand_labels(tmp_path):
    path = tmp_path / "labels.csv"
    marks = [
        ("q1", "gold", 1, "1"),
        ("q1", "extra", 0, "1"),
        ("q1", "other", 0, "0"),
        ("q2", "gold2", 1, "1"),
        ("q2", "blank", 0, ""),
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        for qid, pid, gold, relevant in marks:
            writer.writerow(
                {"question_id": qid, "passage_id": pid, "is_squad_gold": gold, "relevant": relevant}
            )
    assert load_hand_labels(path) == ({"q1": {"gold", "extra"}, "q2": {"gold2"}}, 1)
    assert load_hand_labels(tmp_path / "missing.csv") == ({}, 0)


def test_evaluator_rows_and_summary():
    retriever = StubRetriever(RANKED)
    evaluator = Evaluator(retriever)
    rows = evaluator.run(QUESTIONS)
    assert retriever.calls == len(QUESTIONS) + 1
    assert [r["recall@1"] for r in rows] == [1.0, 0.0]
    assert [r["recall@5"] for r in rows] == [1.0, 1.0]
    assert [r["rr@10"] for r in rows] == [1.0, pytest.approx(1 / 3)]
    assert [r["first_relevant_rank"] for r in rows] == [1, 3]
    assert all(r["latency_ms"] >= 0 for r in rows)

    summary = evaluator.summarise(rows)
    assert summary["questions"] == 2
    assert list(summary["recall"]) == ["1", "3", "5", "10"]
    assert summary["mrr@10"]["mean"] == 0.6667
    assert summary["not_found_in_top_10"] == 0


def test_hand_label_adds_relevant():
    rows = Evaluator(StubRetriever(RANKED)).run(QUESTIONS, {"q1": {"a", "missing"}})
    assert rows[0]["n_relevant"] == 2
    assert rows[0]["recall@5"] == 0.5


def test_write_results(tmp_path):
    evaluator = Evaluator(StubRetriever(RANKED))
    rows = evaluator.run(QUESTIONS)
    summary = evaluator.summarise(rows)
    write_results(rows, summary, tmp_path / "out")
    text = (tmp_path / "out" / "retrieval_eval.json").read_text(encoding="utf-8")
    assert json.loads(text) == summary
    with open(tmp_path / "out" / "retrieval_per_question.csv", encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == len(rows)


def test_end_to_end(passages, fake_embedder):
    index, _ = build_index(passages, Chunker(max_words=10, overlap=2), fake_embedder)
    questions = [
        {"id": "q1", "question": "Which way does a bishop move on the board?", "passage_id": "p1"},
        {"id": "q2", "question": "Penguins in Antarctica", "passage_id": "p3"},
    ]
    for question in questions:
        question["title"] = "T"
    rows = Evaluator(Retriever(index, fake_embedder), k_values=(1, 3)).run(questions)
    assert [r["recall@1"] for r in rows] == [1.0, 1.0]
