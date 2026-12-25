import csv
import json

import pytest

from rag.chunking import Chunker
from rag.evaluate import (
    Evaluator,
    bootstrap_ci,
    compare_runs,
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


def test_write_results_name(tmp_path):
    evaluator = Evaluator(StubRetriever(RANKED))
    rows = evaluator.run(QUESTIONS)
    summary = evaluator.summarise(rows)
    write_results(rows, summary, tmp_path / "default")
    write_results(rows, summary, tmp_path / "other", name="reranked")
    default = sorted(path.name for path in (tmp_path / "default").iterdir())
    other = sorted(path.name for path in (tmp_path / "other").iterdir())
    assert default == ["retrieval_eval.json", "retrieval_per_question.csv"]
    assert other == ["reranked_eval.json", "reranked_per_question.csv"]


def make_row(qid, rank, latency):
    ranked = ["x"] * 10
    if rank:
        ranked[rank - 1] = "gold"
    row = {"question_id": qid, "first_relevant_rank": rank, "latency_ms": latency}
    for k in (1, 3, 5, 10):
        row[f"recall@{k}"] = recall_at_k(ranked, {"gold"}, k)
    row["rr@10"] = reciprocal_rank(ranked, {"gold"}, 10)
    return row


def test_compare_runs():
    before = [make_row("q1", 0, 1.0), make_row("q2", 1, 2.0), make_row("q3", 3, 3.0)]
    # different order on purpose, rows are matched by id
    after = [make_row("q3", 3, 8.0), make_row("q1", 2, 31.0), make_row("q2", 0, 22.0)]
    compare = compare_runs(before, after)

    assert compare["questions"] == 3
    assert compare["first_relevant_rank"] == {"improved": 1, "worse": 1, "same": 1}
    recall1 = compare["metrics"]["recall@1"]
    assert (recall1["before"], recall1["after"], recall1["delta"]["mean"]) == (0.3333, 0.0, -0.3333)
    mrr = compare["metrics"]["mrr@10"]
    assert (mrr["before"], mrr["after"], mrr["delta"]["mean"]) == (0.4444, 0.2778, -0.1667)
    # median of the differences (30, 20, 5), which isn't the difference of the medians
    assert compare["latency_ms"] == {
        "before_median": 2.0,
        "after_median": 22.0,
        "added_median": 20.0,
    }


def test_compare_runs_identical():
    rows = [make_row("q1", 0, 1.0), make_row("q2", 1, 2.0)]
    compare = compare_runs(rows, rows)
    for metric in compare["metrics"].values():
        assert metric["delta"] == {"mean": 0.0, "low": 0.0, "high": 0.0}
    assert compare["first_relevant_rank"] == {"improved": 0, "worse": 0, "same": 2}


def test_compare_runs_mismatched_ids():
    with pytest.raises(ValueError):
        compare_runs([make_row("q1", 1, 1.0)], [make_row("q2", 1, 1.0)])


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
