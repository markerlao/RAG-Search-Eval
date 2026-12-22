from pathlib import Path

import pytest

from rag.data import SquadCorpusBuilder, load_squad, read_jsonl, write_jsonl

FIXTURE = Path(__file__).parent / "fixtures" / "mini_squad.json"


@pytest.fixture
def builder():
    return SquadCorpusBuilder(load_squad(str(FIXTURE)))


def all_questions(builder):
    return {q["id"]: q for q in builder.questions(n=1000)}


def test_load_squad_from_local_path():
    assert len(load_squad(str(FIXTURE))["data"]) == 3


def test_passages(builder):
    passages = builder.passages()
    assert [p["id"] for p in passages] == [
        "p00_000",
        "p00_001",
        "p01_000",
        "p01_001",
        "p02_000",
        "p02_001",
    ]
    assert [p["title"] for p in passages[::2]] == ["Solar System", "Amazon River", "Printing press"]
    assert passages[0]["text"].startswith("Mercury is")
    assert passages[5]["text"].startswith("The press used")


def test_only_answerable(builder):
    assert "s3" not in all_questions(builder)


def test_duplicate_answers_removed(builder):
    assert all_questions(builder)["s1"]["answers"] == [{"text": "Mercury", "start": 0}]


def test_bad_answers_dropped_and_counted(builder):
    rows = all_questions(builder)
    assert len(rows["s4"]["answers"]) == 1
    assert "a6" not in rows
    assert builder.dropped_answers == 2
    builder.questions()
    assert builder.dropped_answers == 2


def test_duplicate_question_skipped(builder):
    rows = all_questions(builder)
    assert "s1" in rows
    assert "s6" not in rows


@pytest.mark.parametrize("k", [1, 2, 3])
def test_round_robin(builder, k):
    titles = {q["title"] for q in builder.questions(n=k)}
    assert len(titles) == k


def test_seed(builder):
    assert builder.questions(n=10, seed=1) == builder.questions(n=10, seed=1)
    first = [q["id"] for q in builder.questions(n=1000, seed=1)]
    second = [q["id"] for q in builder.questions(n=1000, seed=2)]
    assert first != second
    assert sorted(first) == sorted(second)


def test_n_larger_than_pool(builder):
    # 18 questions minus impossible, all-bad-answers and duplicate text
    assert len(builder.questions(n=1000)) == 15


def test_answers_match_passage_text(builder):
    texts = {p["id"]: p["text"] for p in builder.passages()}
    for question in builder.questions(n=1000):
        context = texts[question["passage_id"]]
        for answer in question["answers"]:
            end = answer["start"] + len(answer["text"])
            assert context[answer["start"] : end] == answer["text"]


def test_jsonl_round_trip(tmp_path):
    rows = [{"a": 1}, {"b": "Belém"}]
    path = tmp_path / "nested" / "rows.jsonl"
    write_jsonl(rows, path)
    assert read_jsonl(path) == rows
    assert "Belém" in path.read_text(encoding="utf-8")
