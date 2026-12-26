import argparse
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

from rag.data import passage_id, write_jsonl

WIKI_TITLES = ["IShowSpeed", "XQc", "Kai Cenat", "Logan Paul", "Jake Paul", "RiceGum"]
API_URL = "https://en.wikipedia.org/w/api.php"
# wikipedia's api policy asks for a descriptive one
USER_AGENT = "RAG-Search-Eval/1.0 (https://github.com/markerlao/RAG-Search-Eval)"
HEADING = re.compile(r"^(=+)\s*(.*?)\s*=+$")


# one page per call, the extracts API won't give full text for several at once
def fetch_article(title, opener=urllib.request.urlopen):
    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "redirects": 1,
        "prop": "extracts|revisions",
        "explaintext": 1,
        "rvprop": "ids|timestamp",
        "titles": title,
    }
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with opener(request, timeout=60) as response:
        page = json.loads(response.read())["query"]["pages"][0]

    if page.get("missing"):
        raise ValueError(f"no wikipedia page called {title!r}")
    if not page.get("extract", "").strip():
        raise ValueError(f"empty extract for {title!r}")

    revision = page["revisions"][0]
    slug = urllib.parse.quote(page["title"].replace(" ", "_"))
    return {
        "title": page["title"],
        "requested": title,
        "pageid": page["pageid"],
        "revid": revision["revid"],
        "timestamp": revision["timestamp"],
        "url": f"https://en.wikipedia.org/wiki/{slug}",
        "extract": page["extract"],
    }


class WikiCorpusBuilder:
    # these are link lists and citations, nothing to ask questions about
    SKIP_SECTIONS = frozenset({
        "References",
        "External links",
        "See also",
        "Notes",
        "Further reading",
        "Citations",
        "Sources",
        "Bibliography",
        "Footnotes",
    })

    def __init__(self, articles, min_words=20):
        self.articles = articles
        self.min_words = min_words

    def paragraphs(self, extract):
        section = "Introduction"
        # heading level of the section being skipped, so its subsections go too
        skip_level = None
        for line in extract.splitlines():
            line = line.strip()
            heading = HEADING.match(line)
            if heading:
                level = len(heading.group(1))
                if skip_level is None or level <= skip_level:
                    section = heading.group(2)
                    skip_level = level if section in self.SKIP_SECTIONS else None
                continue
            words = line.split()
            # short lines are mostly captions and stray list items
            if skip_level is None and words and len(words) >= self.min_words:
                yield section, " ".join(words)

    def passages(self):
        rows = []
        for a, article in enumerate(self.articles):
            for p, (section, text) in enumerate(self.paragraphs(article["extract"])):
                rows.append(
                    {
                        "id": passage_id(a, p),
                        "title": article["title"],
                        "section": section,
                        "text": text,
                    }
                )
        return rows

    def sources(self):
        keys = ["title", "requested", "pageid", "revid", "timestamp", "url"]
        sources = []
        for article in self.articles:
            source = {key: article[key] for key in keys}
            source["passages"] = len(list(self.paragraphs(article["extract"])))
            sources.append(source)
        return sources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data")
    parser.add_argument("--titles", nargs="*", default=WIKI_TITLES)
    args = parser.parse_args()

    builder = WikiCorpusBuilder([fetch_article(title) for title in args.titles])
    passages = builder.passages()
    sources = builder.sources()
    write_jsonl(passages, Path(args.out) / "corpus.jsonl")
    # the revision id is only a record: the extracts API always serves the current
    # revision, so the committed corpus file is the pinned copy
    with open(Path(args.out) / "sources.json", "w", encoding="utf-8") as f:
        json.dump(sources, f, indent=2, ensure_ascii=False)
        f.write("\n")

    for source in sources:
        print(f"{source['title']}: {source['passages']} passages")
    print(f"total: {len(passages)} passages")


if __name__ == "__main__":
    main()
