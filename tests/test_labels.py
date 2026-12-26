import csv

import pytest

from rag.labels import COLUMNS, LabelSheet


class FakeRetriever:
    def search(self, question, k):
        return [(pid, 0.5, {}) for pid in ["p1", "p0", "p2"][:k]]


QUESTION = {
    "id": "q1",
    "question": "What erupts?",
    "passage_id": "p0",
    "title": "Volcano",
    "answers": [{"text": text} for text in ["Lava", "crater", "Lava"]],
}


@pytest.fixture
def sheet(passages):
    return LabelSheet(FakeRetriever(), {p["id"]: p for p in passages}, n_questions=3, k=2)


def test_pick_questions_spreads_over_articles(sheet):
    # 6 from a long article, 1 from a short one: the short one still gets picked
    questions = [{"id": f"a{i}", "title": "A"} for i in range(6)] + [{"id": "b0", "title": "B"}]
    picked = [q["id"] for q in sheet.pick_questions(questions)]
    assert picked == ["a0", "b0", "a1"][: sheet.n_questions]


def test_pick_questions_fewer_than_wanted(sheet):
    questions = [{"id": "a0", "title": "A"}, {"id": "b0", "title": "B"}]
    assert [q["id"] for q in sheet.pick_questions(questions)] == ["a0", "b0"]


def test_rows(sheet, passages):
    rows = sheet.rows([QUESTION])
    assert list(rows[0]) == COLUMNS
    assert [r["rank"] for r in rows] == [1, 2]
    assert [r["passage_id"] for r in rows] == ["p1", "p0"]
    assert [r["is_gold"] for r in rows] == [0, 1]
    assert [r["relevant"] for r in rows] == ["", "1"]
    assert rows[0]["answers"] == "Lava | crater"
    assert rows[1]["passage_text"] == passages[0]["text"]


def test_write_keeps_hand_labels(sheet, tmp_path):
    path = tmp_path / "eval" / "labels.csv"
    assert sheet.write([QUESTION], path) == 2
    path.write_text("hand labels", encoding="utf-8")
    with pytest.raises(FileExistsError, match="overwrite"):
        sheet.write([QUESTION], path)
    assert path.read_text(encoding="utf-8") == "hand labels"

    assert sheet.write([QUESTION], path, force=True) == 2
    with open(path, encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == 2
