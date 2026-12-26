import argparse
import csv
from pathlib import Path

from rag.data import read_jsonl
from rag.embed import Embedder
from rag.index import Retriever, VectorIndex

COLUMNS = [
    "question_id",
    "question",
    "answers",
    "rank",
    "passage_id",
    "is_gold",
    "relevant",
    "passage_text",
]


class LabelSheet:
    def __init__(self, retriever, passages_by_id, n_questions=30, k=5):
        self.retriever = retriever
        self.passages_by_id = passages_by_id
        self.n_questions = n_questions
        self.k = k

    def pick_questions(self, questions):
        # take one per article in turn, otherwise every 4th question skips the short articles
        by_title = {}
        for question in questions:
            by_title.setdefault(question["title"], []).append(question)
        picked = []
        depth = 0
        while len(picked) < self.n_questions and depth < len(questions):
            for rows in by_title.values():
                if depth < len(rows) and len(picked) < self.n_questions:
                    picked.append(rows[depth])
            depth += 1
        return picked

    def rows(self, questions):
        rows = []
        for question in self.pick_questions(questions):
            answers = " | ".join(dict.fromkeys(a["text"] for a in question["answers"]))
            results = self.retriever.search(question["question"], self.k)
            for rank, (pid, _, _) in enumerate(results, 1):
                gold = int(pid == question["passage_id"])
                rows.append(
                    {
                        "question_id": question["id"],
                        "question": question["question"],
                        "answers": answers,
                        "rank": rank,
                        "passage_id": pid,
                        "is_gold": gold,
                        "relevant": "1" if gold else "",
                        "passage_text": self.passages_by_id[pid]["text"],
                    }
                )
        return rows

    def write(self, questions, path, force=False):
        path = Path(path)
        if path.exists() and not force:
            raise FileExistsError(f"{path} exists, writing would overwrite your hand labels")
        rows = self.rows(questions)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="index")
    parser.add_argument("--corpus", default="data/corpus.jsonl")
    parser.add_argument("--questions", default="data/questions.jsonl")
    parser.add_argument("--out", default="eval/labels_to_do.csv")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    # exit cleanly so re-running the workflow is harmless
    if Path(args.out).exists() and not args.force:
        print(f"{args.out} already exists, leaving it alone (--force to overwrite)")
        return

    index, meta = VectorIndex.load(args.index)
    retriever = Retriever(index, Embedder(meta["model"]))
    passages_by_id = {p["id"]: p for p in read_jsonl(args.corpus)}
    sheet = LabelSheet(retriever, passages_by_id, args.n, args.k)
    questions = read_jsonl(args.questions)
    count = sheet.write(questions, args.out, force=args.force)

    with open(args.out, encoding="utf-8", newline="") as f:
        hits = sum(row["is_gold"] == "1" for row in csv.DictReader(f))
    picked = len(sheet.pick_questions(questions))
    print(f"wrote {count} rows to {args.out}")
    print(f"gold passage in top {args.k}: {hits} of {picked} questions")


if __name__ == "__main__":
    main()
