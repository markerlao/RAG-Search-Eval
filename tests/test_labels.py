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
    "answers": [{"text": text} for text in ["Lava", "crater", "Lava"]],
}


@pytest.fixture
def sheet(passages):
    return LabelSheet(FakeRetriever(), {p["id"]: p for p in passages}, n_questions=3, k=2)


def test_pick_questions(sheet):
    assert sheet.pick_questions(list(range(10))) == [0, 3, 6]
    assert sheet.pick_questions([0, 1]) == [0, 1]


def test_rows(sheet, passages):
    rows = sheet.rows([QUESTION])
    assert list(rows[0]) == COLUMNS
    assert [r["rank"] for r in rows] == [1, 2]
    assert [r["passage_id"] for r in rows] == ["p1", "p0"]
    assert [r["is_squad_gold"] for r in rows] == [0, 1]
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
