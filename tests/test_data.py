from rag.data import passage_id, read_jsonl, write_jsonl


def test_passage_id():
    assert passage_id(0, 0) == "p00_000"
    assert passage_id(5, 42) == "p05_042"


def test_jsonl_round_trip(tmp_path):
    rows = [{"a": 1}, {"b": "Belém"}]
    path = tmp_path / "nested" / "rows.jsonl"
    write_jsonl(rows, path)
    assert read_jsonl(path) == rows
    assert "Belém" in path.read_text(encoding="utf-8")
