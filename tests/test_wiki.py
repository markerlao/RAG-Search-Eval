import io
import json
import urllib.parse

import pytest

from rag.wiki import USER_AGENT, WikiCorpusBuilder, fetch_article

LONG = "word " * 20

EXTRACT = f"""Intro   paragraph {LONG}

== Career ==
Career paragraph {LONG}
=== Boxing ===
Boxing paragraph {LONG}
A short caption.

== References ==
Reference line {LONG}
=== Citations ===
Citation line {LONG}
=== Online ===
Online line {LONG}

== Personal life ==
Personal paragraph {LONG}
"""


class FakeOpener:
    def __init__(self, page):
        self.page = page
        self.request = None
        self.timeout = None

    def __call__(self, request, timeout):
        self.request = request
        self.timeout = timeout
        # BytesIO already works as a context manager with .read()
        return io.BytesIO(json.dumps({"query": {"pages": [self.page]}}).encode())


def make_page(**changes):
    page = {
        "pageid": 7,
        "title": "Some Streamer (YouTuber)",
        "extract": "Some text.",
        "revisions": [{"revid": 99, "timestamp": "2026-01-02T03:04:05Z"}],
    }
    page.update(changes)
    return page


def make_article(title, extract):
    return {
        "title": title,
        "requested": title.lower(),
        "pageid": 1,
        "revid": 2,
        "timestamp": "t",
        "url": "u",
        "extract": extract,
    }


def test_fetch_article():
    opener = FakeOpener(make_page())
    assert fetch_article("Old name", opener=opener) == {
        "title": "Some Streamer (YouTuber)",
        "requested": "Old name",
        "pageid": 7,
        "revid": 99,
        "timestamp": "2026-01-02T03:04:05Z",
        "url": "https://en.wikipedia.org/wiki/Some_Streamer_%28YouTuber%29",
        "extract": "Some text.",
    }
    assert opener.timeout == 60
    assert opener.request.get_header("User-agent") == USER_AGENT
    query = urllib.parse.urlsplit(opener.request.full_url).query
    assert dict(urllib.parse.parse_qsl(query)) == {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "redirects": "1",
        "prop": "extracts|revisions",
        "explaintext": "1",
        "rvprop": "ids|timestamp",
        "titles": "Old name",
    }


@pytest.mark.parametrize("changes", [{"missing": True}, {"extract": ""}])
def test_fetch_article_bad_page(changes):
    with pytest.raises(ValueError, match="Nobody"):
        fetch_article("Nobody", opener=FakeOpener(make_page(**changes)))


def test_paragraphs():
    found = list(WikiCorpusBuilder([]).paragraphs(EXTRACT))
    assert [section for section, _ in found] == [
        "Introduction",
        "Career",
        "Boxing",
        "Personal life",
    ]
    assert found[0][1] == ("Intro paragraph " + LONG).strip()


def test_passages_and_sources():
    builder = WikiCorpusBuilder(
        [make_article("First", EXTRACT), make_article("Second", f"Only paragraph {LONG}")]
    )
    passages = builder.passages()
    assert [p["id"] for p in passages] == ["p00_000", "p00_001", "p00_002", "p00_003", "p01_000"]
    assert [p["title"] for p in passages] == ["First"] * 4 + ["Second"]
    assert passages[2]["section"] == "Boxing"
    assert passages[4]["section"] == "Introduction"

    sources = builder.sources()
    assert [s["passages"] for s in sources] == [4, 1]
    assert sources[1]["requested"] == "second"
    assert "extract" not in sources[0]
