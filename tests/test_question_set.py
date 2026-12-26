from pathlib import Path

from rag.data import read_jsonl

DATA = Path(__file__).parent.parent / "data"


def load():
    passages = {p["id"]: p for p in read_jsonl(DATA / "corpus.jsonl")}
    return passages, read_jsonl(DATA / "questions.jsonl")


def test_enough_questions():
    _, questions = load()
    assert len(questions) >= 100


def test_ids_and_questions_are_unique():
    _, questions = load()
    assert len({q["id"] for q in questions}) == len(questions)
    assert len({q["question"].lower() for q in questions}) == len(questions)


def test_questions_point_at_real_passages():
    passages, questions = load()
    for q in questions:
        assert q["passage_id"] in passages, q["id"]
        assert q["title"] == passages[q["passage_id"]]["title"], q["id"]


def test_answer_offsets():
    passages, questions = load()
    for q in questions:
        text = passages[q["passage_id"]]["text"]
        assert q["answers"], q["id"]
        for a in q["answers"]:
            assert a["text"], q["id"]
            assert text[a["start"] : a["start"] + len(a["text"])] == a["text"], q["id"]


def test_one_question_per_passage():
    _, questions = load()
    assert len({q["passage_id"] for q in questions}) == len(questions)
