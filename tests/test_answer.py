import csv
import json
from types import SimpleNamespace

import pytest
from test_llm import FakeClient

from rag.answer import (
    Answerer,
    AnswerEvaluator,
    build_prompt,
    contains_answer,
    is_refusal,
    parse_citations,
    rescore,
    write_answer_results,
)
from rag.llm import GeminiClient

PASSAGES = {
    "a": {"id": "a", "title": "Speed", "text": "Speed signed with Warner Records."},
    "b": {"id": "b", "title": "xQc", "text": "xQc was born in 1995."},
}


class StubRetriever:
    def __init__(self):
        self.asked = []

    def search(self, question, k):
        self.asked.append((question, k))
        # chunk text is partial on purpose, the answerer should use the full passage
        return [("a", 0.9, {"text": "Speed"}), ("b", 0.1, {"text": "xQc"})][:k]


def make_answerer(text="Warner Records [1]"):
    usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=10)
    llm = GeminiClient(client=FakeClient(text, usage))
    return Answerer(StubRetriever(), llm, PASSAGES)


def test_build_prompt():
    prompt = build_prompt("who?", [PASSAGES["a"], PASSAGES["b"]])
    assert "[1] Speed: Speed signed with Warner Records.\n[2] xQc: xQc was born in 1995." in prompt
    assert "Question: who?" in prompt
    assert '"I don\'t know"' in prompt


@pytest.mark.parametrize(
    "text, expected",
    [
        ("yes [1]", [1]),
        ("[2][3] and [2]", [2, 3]),
        ("[3, 1]", [1, 3]),
        ("[0] [6] [2, 9]", [2]),
        ("no citations, born 1995", []),
        ("[a] [1.5]", []),
    ],
)
def test_parse_citations(text, expected):
    assert parse_citations(text, 5) == expected


def test_contains_answer():
    assert contains_answer("Born on November 12, 1995.", ["november 12  1995"])
    assert contains_answer("It was  WARNER records! [1]", ["x", "Warner Records"])
    assert not contains_answer("Sony [1]", ["Warner Records"])
    assert not contains_answer("Sony [1]", ["1"])
    assert not contains_answer("anything", ["..."])
    # whole words only
    assert not contains_answer("for example", ["AMP"])
    assert contains_answer("He's in AMP [2]", ["AMP"])
    assert contains_answer("21 Savage's appearance [1]", ["21 Savage"])
    assert contains_answer("21 Savage’s appearance", ["21 Savage"])


@pytest.mark.parametrize(
    "text, expected",
    [("I don't know", True), ("i dont know.", True), ("I don’t know [1]", True), ("Sony", False)],
)
def test_is_refusal(text, expected):
    assert is_refusal(text) is expected


def test_answerer():
    answerer = make_answerer()
    result = answerer.answer("which label?")
    assert result["answer"] == "Warner Records [1]"
    assert result["cited_passage_ids"] == ["a"]
    assert result["sources"][0]["text"] == PASSAGES["a"]["text"]
    assert [s["n"] for s in result["sources"]] == [1, 2]
    assert answerer.retriever.asked == [("which label?", 5)]
    assert result["input_tokens"] == 100
    assert result["output_tokens"] == 10
    assert result["thinking_tokens"] == 0
    assert result["cost_usd"] == pytest.approx((100 * 0.30 + 10 * 2.50) / 1e6)
    assert result["total_ms"] == pytest.approx(result["retrieval_ms"] + result["llm_ms"])


QUESTIONS = [
    {
        "id": "q1",
        "question": "which label?",
        "passage_id": "a",
        "title": "Speed",
        "answers": [{"text": "Warner Records"}],
    },
    {
        "id": "q2",
        "question": "when?",
        "passage_id": "b",
        "title": "xQc",
        "answers": [{"text": "1995"}],
    },
]


def test_evaluator(tmp_path, monkeypatch):
    # fake clock that only moves when we sleep, so a pause inside a timer would show up
    clock = [0.0]
    pauses = []

    def fake_sleep(seconds):
        pauses.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr("time.perf_counter", lambda: clock[0])
    answerer = make_answerer()
    evaluator = AnswerEvaluator(answerer, pause=7, sleep=fake_sleep)
    rows = evaluator.run(QUESTIONS)

    assert pauses == [7]
    assert [row["total_ms"] for row in rows] == [0, 0]
    # one warm up search before the two timed ones
    assert len(answerer.retriever.asked) == 3
    assert [row["contains_answer"] for row in rows] == [1, 0]
    assert [row["cited_relevant"] for row in rows] == [1, 0]
    assert [row["refused"] for row in rows] == [0, 0]
    assert [row["n_cited"] for row in rows] == [1, 1]
    # a hand label makes the cited passage count for q2
    assert evaluator.run(QUESTIONS, {"q2": {"a"}})[1]["cited_relevant"] == 1

    summary = evaluator.summarise(rows)
    assert summary["questions"] == 2
    assert summary["k"] == 5
    assert summary["contains_answer"]["mean"] == 0.5
    assert set(summary["latency_ms"]) == {"retrieval", "llm", "total"}
    assert set(summary["latency_ms"]["llm"]) == {"median", "p95"}
    assert summary["tokens_per_question"] == {"input": 100, "output": 10, "thinking": 0}
    assert summary["cost_usd"]["total"] == pytest.approx(2 * rows[0]["cost_usd"])

    write_answer_results(rows, summary, tmp_path)
    assert json.loads((tmp_path / "answer_eval.json").read_text()) == summary

    # rescoring the saved files with no api calls gives the same summary back
    assert rescore(tmp_path, QUESTIONS) == summary
    # and picks up a changed gold answer
    changed = [QUESTIONS[0], dict(QUESTIONS[1], answers=[{"text": "Warner Records"}])]
    assert rescore(tmp_path, changed)["contains_answer"]["mean"] == 1.0
    with open(tmp_path / "answer_per_question.csv", newline="") as f:
        assert [row["question_id"] for row in csv.DictReader(f)] == ["q1", "q2"]


class BrokenLLM:
    model = "broken"

    def __init__(self, fail_on):
        self.fail_on = fail_on
        self.calls = []

    def generate(self, prompt):
        if any(word in prompt for word in self.fail_on):
            raise RuntimeError("429")
        self.calls.append({"input_tokens": 1, "output_tokens": 1, "thinking_tokens": 0, "seconds": 0.5})
        return "Warner Records [1]"


def test_failed_call_scores_zero_and_run_continues():
    answerer = Answerer(StubRetriever(), BrokenLLM(["when?"]), PASSAGES)
    evaluator = AnswerEvaluator(answerer)
    rows = evaluator.run([QUESTIONS[1], QUESTIONS[0]])
    assert [row["error"] for row in rows] == [1, 0]
    assert [row["contains_answer"] for row in rows] == [0, 1]

    summary = evaluator.summarise(rows)
    assert summary["failed_calls"] == 1
    assert summary["contains_answer"]["mean"] == 0.5
    # timings only from calls that worked
    assert summary["latency_ms"]["llm"]["median"] == 500


def test_stops_after_three_failures_in_a_row():
    answerer = Answerer(StubRetriever(), BrokenLLM(["Question"]), PASSAGES)
    with pytest.raises(RuntimeError, match="in a row"):
        AnswerEvaluator(answerer).run(QUESTIONS * 2)
