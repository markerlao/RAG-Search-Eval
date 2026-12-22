import argparse
import json
import random
import urllib.request
from pathlib import Path

# pinned commit so the corpus can't change under us
SQUAD_COMMIT = "eee5fdbf62f8613a7812b03419e6b29617b74fd1"
SQUAD_URL = (
    "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/"
    f"{SQUAD_COMMIT}/dataset/dev-v2.0.json"
)


def clean_title(title):
    return title.replace("_", " ")


def passage_id(article_index, paragraph_index):
    return f"p{article_index:02d}_{paragraph_index:03d}"


class SquadCorpusBuilder:
    def __init__(self, squad):
        self.articles = squad["data"]
        self.dropped_answers = 0

    def passages(self):
        rows = []
        for a, article in enumerate(self.articles):
            for p, paragraph in enumerate(article["paragraphs"]):
                rows.append(
                    {
                        "id": passage_id(a, p),
                        "title": clean_title(article["title"]),
                        "text": paragraph["context"],
                    }
                )
        return rows

    def questions(self, n=120, seed=22):
        by_article = self._answerable_by_article()
        rng = random.Random(seed)
        for rows in by_article:
            rng.shuffle(rows)

        # round robin so one long article doesn't take over the question set
        picked = []
        depth = 0
        longest = max((len(rows) for rows in by_article), default=0)
        while depth < longest and len(picked) < n:
            for rows in by_article:
                if depth < len(rows) and len(picked) < n:
                    picked.append(rows[depth])
            depth += 1
        return picked

    def _answerable_by_article(self):
        # reset here so calling questions() twice doesn't double count
        self.dropped_answers = 0
        seen = set()
        by_article = []
        for a, article in enumerate(self.articles):
            rows = []
            for p, paragraph in enumerate(article["paragraphs"]):
                for qa in paragraph["qas"]:
                    if qa["is_impossible"] or not qa["answers"]:
                        continue
                    answers = self._good_answers(qa["answers"], paragraph["context"])
                    text = qa["question"].strip()
                    if not answers or text.lower() in seen:
                        continue
                    seen.add(text.lower())
                    rows.append(
                        {
                            "id": qa["id"],
                            "question": text,
                            "passage_id": passage_id(a, p),
                            "title": clean_title(article["title"]),
                            "answers": answers,
                        }
                    )
            by_article.append(rows)
        return by_article

    def _good_answers(self, answers, context):
        good = []
        seen = set()
        for answer in answers:
            text = answer["text"]
            start = answer["answer_start"]
            # some squad answers repeat, keep one copy
            if (text, start) in seen:
                continue
            seen.add((text, start))
            if context[start : start + len(text)] != text:
                self.dropped_answers += 1
                continue
            good.append({"text": text, "start": start})
        return good


def write_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_squad(source):
    if source.startswith("http"):
        with urllib.request.urlopen(source, timeout=60) as response:
            return json.load(response)
    with open(source, encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=SQUAD_URL)
    parser.add_argument("--out", default="data")
    parser.add_argument("--n", type=int, default=120)
    parser.add_argument("--seed", type=int, default=22)
    args = parser.parse_args()

    builder = SquadCorpusBuilder(load_squad(args.source))
    passages = builder.passages()
    questions = builder.questions(n=args.n, seed=args.seed)
    write_jsonl(passages, Path(args.out) / "corpus.jsonl")
    write_jsonl(questions, Path(args.out) / "questions.jsonl")

    per_article = {clean_title(article["title"]): 0 for article in builder.articles}
    for question in questions:
        per_article[question["title"]] += 1

    print(f"articles: {len(builder.articles)}")
    print(f"passages: {len(passages)}")
    print(f"questions: {len(questions)}")
    print(f"questions per article: min {min(per_article.values())} max {max(per_article.values())}")
    print(f"dropped answers: {builder.dropped_answers}")


if __name__ == "__main__":
    main()
