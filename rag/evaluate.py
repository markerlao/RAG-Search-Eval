import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from rag.data import read_jsonl
from rag.embed import Embedder
from rag.index import Retriever, VectorIndex
from rag.rerank import DEFAULT_RERANK_MODEL, Reranker, RerankingRetriever

N_RESAMPLES = 2000


def load_hand_labels(path):
    path = Path(path)
    if not path.exists():
        return {}, 0

    relevant_by_question = {}
    labelled = set()
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            mark = row["relevant"].strip()
            if mark == "1":
                relevant_by_question.setdefault(row["question_id"], set()).add(row["passage_id"])
            # gold rows come pre-filled, so only non-gold marks show a human looked
            if row["is_gold"] == "0" and mark in ("0", "1"):
                labelled.add(row["question_id"])
    return relevant_by_question, len(labelled)


def recall_at_k(ranked_ids, relevant, k):
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked_ids[:k])) / len(relevant)


def reciprocal_rank(ranked_ids, relevant, k):
    for rank, pid in enumerate(ranked_ids[:k], 1):
        if pid in relevant:
            return 1 / rank
    return 0.0


def bootstrap_ci(values, n_resamples=N_RESAMPLES, seed=0):
    if len(values) == 0:
        raise ValueError("need at least one value")
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[picks].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(values.mean()), 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
    }


class Evaluator:
    def __init__(self, retriever, k_values=(1, 3, 5, 10), mrr_k=10):
        self.retriever = retriever
        self.k_values = k_values
        self.mrr_k = mrr_k
        self.depth = max(max(k_values), mrr_k)

    def run(self, questions, relevant_by_question=None):
        relevant_by_question = relevant_by_question or {}
        if questions:
            # first call warms up torch, don't time it
            self.retriever.search(questions[0]["question"], self.depth)

        rows = []
        for question in questions:
            gold = question["passage_id"]
            relevant = {gold} | relevant_by_question.get(question["id"], set())

            start = time.perf_counter()
            results = self.retriever.search(question["question"], self.depth)
            latency_ms = (time.perf_counter() - start) * 1000
            ranked_ids = [pid for pid, _, _ in results]

            first_rank = 0
            for rank, pid in enumerate(ranked_ids, 1):
                if pid in relevant:
                    first_rank = rank
                    break

            row = {
                "question_id": question["id"],
                "title": question["title"],
                "gold_passage_id": gold,
                "n_relevant": len(relevant),
                "first_relevant_rank": first_rank,
            }
            for k in self.k_values:
                row[f"recall@{k}"] = recall_at_k(ranked_ids, relevant, k)
            row[f"rr@{self.mrr_k}"] = reciprocal_rank(ranked_ids, relevant, self.mrr_k)
            row["latency_ms"] = round(latency_ms, 3)
            rows.append(row)
        return rows

    def summarise(self, rows, labelled_questions=0, seed=0):
        recall = {}
        for k in self.k_values:
            recall[str(k)] = bootstrap_ci([row[f"recall@{k}"] for row in rows], seed=seed)
        reciprocal = [row[f"rr@{self.mrr_k}"] for row in rows]
        latency = [row["latency_ms"] for row in rows]
        return {
            "questions": len(rows),
            "hand_labelled_questions": labelled_questions,
            "relevance": (
                "source paragraph the question was written from, "
                "plus any passage hand-labelled relevant"
            ),
            "bootstrap_resamples": N_RESAMPLES,
            "recall": recall,
            f"mrr@{self.mrr_k}": bootstrap_ci(reciprocal, seed=seed),
            "latency_ms": {
                "median": round(float(np.median(latency)), 3),
                "p95": round(float(np.percentile(latency, 95)), 3),
                "mean": round(float(np.mean(latency)), 3),
            },
            f"not_found_in_top_{self.depth}": sum(row["first_relevant_rank"] == 0 for row in rows),
        }


def compare_runs(before_rows, after_rows, k_values=(1, 3, 5, 10), mrr_k=10, seed=0):
    after_by_id = {row["question_id"]: row for row in after_rows}
    if {row["question_id"] for row in before_rows} != set(after_by_id):
        raise ValueError("the two runs have different question ids")
    pairs = [(row, after_by_id[row["question_id"]]) for row in before_rows]

    # names of the row columns, and what we call them in the output
    names = {f"recall@{k}": f"recall@{k}" for k in k_values}
    names[f"rr@{mrr_k}"] = f"mrr@{mrr_k}"

    metrics = {}
    for column, name in names.items():
        before = [b[column] for b, _ in pairs]
        after = [a[column] for _, a in pairs]
        # paired bootstrap: both runs saw the same questions, so resampling the differences
        # takes out the noise from some questions just being harder than others
        diffs = [a[column] - b[column] for b, a in pairs]
        metrics[name] = {
            "before": round(float(np.mean(before)), 4),
            "after": round(float(np.mean(after)), 4),
            "delta": bootstrap_ci(diffs, seed=seed),
        }

    ranks = {"improved": 0, "worse": 0, "same": 0}
    for b, a in pairs:
        # 0 means not found, which is worse than any real rank
        old = b["first_relevant_rank"] or float("inf")
        new = a["first_relevant_rank"] or float("inf")
        if new < old:
            ranks["improved"] += 1
        elif new > old:
            ranks["worse"] += 1
        else:
            ranks["same"] += 1

    before_ms = [b["latency_ms"] for b, _ in pairs]
    after_ms = [a["latency_ms"] for _, a in pairs]
    added_ms = [a["latency_ms"] - b["latency_ms"] for b, a in pairs]
    return {
        "questions": len(pairs),
        "metrics": metrics,
        "first_relevant_rank": ranks,
        "latency_ms": {
            "before_median": round(float(np.median(before_ms)), 3),
            "after_median": round(float(np.median(after_ms)), 3),
            "added_median": round(float(np.median(added_ms)), 3),
        },
    }


def write_results(rows, summary, out_dir, name="retrieval"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    with open(out_dir / f"{name}_per_question.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def format_ci(name, ci):
    return f"{name:<10} {ci['mean']:.4f}  [{ci['low']:.4f}, {ci['high']:.4f}]"


def format_comparison(compare):
    lines = [f"{'metric':<10} before  after   delta    95% interval"]
    for name, metric in compare["metrics"].items():
        delta = metric["delta"]
        lines.append(
            f"{name:<10} {metric['before']:.4f}  {metric['after']:.4f}  "
            f"{delta['mean']:+.4f}  [{delta['low']:+.4f}, {delta['high']:+.4f}]"
        )
    ranks = compare["first_relevant_rank"]
    lines.append(
        f"first relevant rank: {ranks['improved']} improved, {ranks['worse']} worse, "
        f"{ranks['same']} same"
    )
    latency = compare["latency_ms"]
    lines.append(
        f"latency ms median: before {latency['before_median']}, after {latency['after_median']}, "
        f"added {latency['added_median']}"
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="index")
    parser.add_argument("--questions", default="data/questions.jsonl")
    parser.add_argument("--labels", default="eval/labels_to_do.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    args = parser.parse_args()

    index, meta = VectorIndex.load(args.index)
    retriever = Retriever(index, Embedder(meta["model"]))
    evaluator = Evaluator(retriever)
    relevant_by_question, labelled = load_hand_labels(args.labels)
    questions = read_jsonl(args.questions)
    rows = evaluator.run(questions, relevant_by_question)
    summary = evaluator.summarise(rows, labelled, seed=args.seed)
    write_results(rows, summary, args.out)

    for k in evaluator.k_values:
        print(format_ci(f"recall@{k}", summary["recall"][str(k)]))
    print(format_ci(f"mrr@{evaluator.mrr_k}", summary[f"mrr@{evaluator.mrr_k}"]))
    latency = summary["latency_ms"]
    print(f"latency ms: median {latency['median']}, p95 {latency['p95']}")
    print(f"hand-labelled questions: {labelled} of {summary['questions']}")
    not_found = summary[f"not_found_in_top_{evaluator.depth}"]
    print(f"not found in top {evaluator.depth}: {not_found}")

    if not args.rerank:
        return

    reranker = Reranker(args.rerank_model)
    second = Evaluator(RerankingRetriever(retriever, reranker, args.candidates))
    reranked_rows = second.run(questions, relevant_by_question)
    reranked = second.summarise(reranked_rows, labelled, seed=args.seed)
    reranked["rerank_model"] = args.rerank_model
    reranked["candidates"] = args.candidates
    write_results(reranked_rows, reranked, args.out, name="reranked")

    compare = compare_runs(rows, reranked_rows, seed=args.seed)
    compare["rerank_model"] = args.rerank_model
    compare["candidates"] = args.candidates
    compare["embed_model"] = meta["model"]
    with open(Path(args.out) / "rerank_compare.json", "w", encoding="utf-8") as f:
        json.dump(compare, f, indent=2)
        f.write("\n")
    print()
    print(format_comparison(compare))


if __name__ == "__main__":
    main()
