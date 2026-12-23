import pytest

from rag.chunking import Chunker, chunk_has_answer


def passage(text):
    return {"id": "p", "title": "T", "text": text}


def test_short_passage_is_one_chunk():
    chunks = Chunker(max_words=4, overlap=1).chunk_passage(passage("one two three four"))
    assert [c["text"] for c in chunks] == ["one two three four"]


def test_long_passage_windows_overlap():
    text = "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9"
    chunks = Chunker(max_words=4, overlap=1).chunk_passage(passage(text))
    assert [c["text"] for c in chunks] == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]
    assert [c["id"] for c in chunks] == ["p_c0", "p_c1", "p_c2"]
    assert all(c["passage_id"] == "p" and c["title"] == "T" for c in chunks)


def test_offsets_match_text_and_whitespace_is_kept():
    text = "  alpha   beta\n\ngamma\tdelta epsilon  zeta "
    chunks = Chunker(max_words=3, overlap=1).chunk_passage(passage(text))
    for chunk in chunks:
        assert text[chunk["start"] : chunk["end"]] == chunk["text"]
    assert chunks[0]["text"] == "alpha   beta\n\ngamma"


def test_empty_text():
    chunker = Chunker()
    assert chunker.chunk_passage(passage("")) == []
    assert chunker.chunk_passage(passage(" \n ")) == []


@pytest.mark.parametrize("max_words, overlap", [(4, 4), (4, 5), (0, 0), (4, -1)])
def test_bad_settings(max_words, overlap):
    with pytest.raises(ValueError):
        Chunker(max_words=max_words, overlap=overlap)


def test_chunk_corpus_is_flat(passages):
    chunks = Chunker(max_words=10, overlap=2).chunk_corpus(passages)
    assert [c["passage_id"] for c in chunks] == ["p0", "p1", "p2", "p2", "p2", "p3"]


def test_chunk_has_answer():
    text = "aa bb cc dd ee ff"
    first, second = Chunker(max_words=3, overlap=0).chunk_passage(passage(text))
    inside = {"text": "bb cc", "start": 3}
    straddling = {"text": "cc dd", "start": 6}
    assert chunk_has_answer(first, inside)
    assert not chunk_has_answer(second, inside)
    assert not chunk_has_answer(first, straddling)
    assert not chunk_has_answer(second, straddling)
