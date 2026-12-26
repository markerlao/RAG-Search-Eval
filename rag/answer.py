import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np

from rag.data import read_jsonl
from rag.embed import Embedder
from rag.evaluate import bootstrap_ci, load_hand_labels
from rag.index import Retriever, VectorIndex
from rag.llm import (
    DEFAULT_MODEL,
    PRICE_PER_M_INPUT,
    PRICE_PER_M_OUTPUT,
    GeminiClient,
    call_cost,
)
from rag.rerank import Reranker, RerankingRetriever

PROMPT = """Answer the question using only the numbered sources below.
Keep it to one or two sentences and cite the sources inline like [1] or [2][3].
If the sources don't contain the answer, reply exactly "I don't know".

Sources:
{sources}

Question: {question}
Answer:"""


def build_prompt(question, passages):
    lines = []
    for n, passage in enumerate(passages, 1):
        lines.append(f"[{n}] {passage['title']}: {passage['text']}")
    return PROMPT.format(sources="\n".join(lines), question=question)


def parse_citations(text, n):
    found = set()
    # matches [2] and also [2, 3]
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        for number in group.split(","):
            if 1 <= int(number) <= n:
                found.add(int(number))
    return sorted(found)


def normalise(text):
    # drop possessives first, "21 Savage's" was turning into "21 savages" and missing the answer
    text = re.sub(r"['’]s\b", "", text.lower())
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def contains_answer(answer_text, gold_answers):
    # drop citations first, otherwise "[1]" counts as containing the answer "1"
    answer = normalise(re.sub(r"\[[\d,\s]+\]", " ", answer_text))
    for gold in gold_answers:
        gold = normalise(gold)
        # pad with spaces so "amp" doesn't match inside "example"
        if gold and f" {gold} " in f" {answer} ":
            return True
    return False


def is_refusal(text):
    return normalise(text).startswith("i dont know")


class Answerer:
    def __init__(self, retriever, llm, passages_by_id, k=5):
        self.retriever = retriever
        self.llm = llm
        self.passages_by_id = passages_by_id
        self.k = k

    def answer(self, question):
        start = time.perf_counter()
        results = self.retriever.search(question, self.k)
        retrieval_ms = (time.perf_counter() - start) * 1000

        sources = []
        for n, (pid, score, _) in enumerate(results, 1):
            # the whole paragraph, the matched chunk can cut off the answer
            passage = self.passages_by_id[pid]
            sources.append(
                {
                    "n": n,
                    "passage_id": pid,
                    "title": passage["title"],
                    "text": passage["text"],
                    "score": score,
                }
            )
        text = self.llm.generate(build_prompt(question, sources))
        call = self.llm.calls[-1]
        # from the client, so time spent waiting between retries isn't counted
        llm_ms = call["seconds"] * 1000

        cited = parse_citations(text, len(sources))
        return {
            "question": question,
            "answer": text,
            "sources": sources,
            "cited_passage_ids": [sources[n - 1]["passage_id"] for n in cited],
            "retrieval_ms": retrieval_ms,
            "llm_ms": llm_ms,
            "total_ms": retrieval_ms + llm_ms,
            "input_tokens": call["input_tokens"],
            "output_tokens": call["output_tokens"],
            "thinking_tokens": call["thinking_tokens"],
            "cost_usd": call_cost(call),
            "error": 0,
        }


# a wrong model name or a used-up daily quota fails every call, no point waiting 2 min on each
MAX_ERRORS_IN_A_ROW = 3


def failed_result():
    result = {"answer": "", "cited_passage_ids": [], "error": 1}
    for name in ("retrieval_ms", "llm_ms", "total_ms", "cost_usd"):
        result[name] = 0.0
    for name in ("input_tokens", "output_tokens", "thinking_tokens"):
        result[name] = 0
    return result


class AnswerEvaluator:
    def __init__(self, answerer, pause=0, sleep=time.sleep):
        self.answerer = answerer
        self.pause = pause
        self.sleep = sleep

    def run(self, questions, relevant_by_question=None):
        relevant_by_question = relevant_by_question or {}
        if questions:
            # first call warms up torch, don't time it
            self.answerer.retriever.search(questions[0]["question"], self.answerer.k)

        rows = []
        errors_in_a_row = 0
        for i, question in enumerate(questions):
            if i > 0 and self.pause:
                self.sleep(self.pause)
            try:
                result = self.answerer.answer(question["question"])
            except Exception as error:
                # one dead question shouldn't throw away the whole run, it just scores 0
                errors_in_a_row += 1
                print(f"{question['id']} failed: {error}", flush=True)
                if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
                    raise RuntimeError("too many failed calls in a row, stopping") from error
                result = failed_result()
            else:
                errors_in_a_row = 0
            relevant = {question["passage_id"]} | relevant_by_question.get(question["id"], set())
            gold_answers = [a["text"] for a in question["answers"]]
            cited = result["cited_passage_ids"]
            rows.append(
                {
                    "question_id": question["id"],
                    "title": question["title"],
                    "contains_answer": int(contains_answer(result["answer"], gold_answers)),
                    "cited_relevant": int(bool(relevant.intersection(cited))),
                    "refused": int(is_refusal(result["answer"])),
                    "error": result["error"],
                    "n_cited": len(cited),
                    "retrieval_ms": round(result["retrieval_ms"], 3),
                    "llm_ms": round(result["llm_ms"], 3),
                    "total_ms": round(result["total_ms"], 3),
                    "input_tokens": result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                    "thinking_tokens": result["thinking_tokens"],
                    "cost_usd": result["cost_usd"],
                    "answer": result["answer"],
                }
            )
            print(f"{i + 1}/{len(questions)} {question['id']}", flush=True)
        return rows

    def summarise(self, rows):
        return summarise_rows(rows, self.answerer.llm.model, self.answerer.k)


def summarise_rows(rows, model, k):
    summary = {"questions": len(rows), "model": model, "k": k}
    summary["failed_calls"] = sum(row["error"] for row in rows)
    # failed calls count as wrong above, but they'd drag the timings to 0, so leave them out
    ok_rows = [row for row in rows if not row["error"]] or rows
    for name in ("contains_answer", "cited_relevant", "refused"):
        summary[name] = bootstrap_ci([row[name] for row in rows])

    summary["latency_ms"] = {}
    for name in ("retrieval", "llm", "total"):
        values = [row[f"{name}_ms"] for row in ok_rows]
        summary["latency_ms"][name] = {
            "median": round(float(np.median(values)), 3),
            "p95": round(float(np.percentile(values, 95)), 3),
        }

    summary["tokens_per_question"] = {}
    for name in ("input", "output", "thinking"):
        mean = np.mean([row[f"{name}_tokens"] for row in ok_rows])
        summary["tokens_per_question"][name] = round(float(mean), 1)

    costs = [row["cost_usd"] for row in ok_rows]
    summary["cost_usd"] = {
        "per_query_mean": round(float(np.mean(costs)), 8),
        "total": round(float(np.sum(costs)), 6),
    }
    summary["price"] = {
        "usd_per_m_input": PRICE_PER_M_INPUT,
        "usd_per_m_output": PRICE_PER_M_OUTPUT,
        "note": "gemini-3.5-flash-lite paid tier list price, thinking tokens counted as output",
    }
    return summary


def write_answer_results(rows, summary, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "answer_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    with open(out_dir / "answer_per_question.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


INT_COLUMNS = ("contains_answer", "cited_relevant", "refused", "error", "n_cited")


def rescore(out_dir, questions):
    # re-marks the saved answers without calling the api again, for when the scoring changes
    out_dir = Path(out_dir)
    old = json.loads((out_dir / "answer_eval.json").read_text(encoding="utf-8"))
    with open(out_dir / "answer_per_question.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    gold_by_id = {q["id"]: [a["text"] for a in q["answers"]] for q in questions}
    for row in rows:
        for name in INT_COLUMNS:
            row[name] = int(row[name])
        for name in ("retrieval_ms", "llm_ms", "total_ms", "cost_usd"):
            row[name] = float(row[name])
        for name in ("input_tokens", "output_tokens", "thinking_tokens"):
            row[name] = int(row[name])
        row["contains_answer"] = int(contains_answer(row["answer"], gold_by_id[row["question_id"]]))
        row["refused"] = int(is_refusal(row["answer"]))

    summary = summarise_rows(rows, old["model"], old["k"])
    write_answer_results(rows, summary, out_dir)
    return summary


def load_retriever(index_dir="index", rerank=True, candidates=20):
    index, meta = VectorIndex.load(index_dir)
    retriever = Retriever(index, Embedder(meta["model"]))
    if rerank:
        return RerankingRetriever(retriever, Reranker(), candidates)
    return retriever


def load_passages(corpus="data/corpus.jsonl"):
    return {p["id"]: p for p in read_jsonl(corpus)}


def load_pipeline(
    index_dir="index",
    corpus="data/corpus.jsonl",
    rerank=True,
    candidates=20,
    model=DEFAULT_MODEL,
):
    # client first so a missing key fails before the slow model loading
    llm = GeminiClient(model)
    retriever = load_retriever(index_dir, rerank, candidates)
    return Answerer(retriever, llm, load_passages(corpus))


def run_ask(args):
    result = load_pipeline().answer(args.question)
    print(result["answer"])
    print()
    for source in result["sources"]:
        print(f"[{source['n']}] {source['title']} ({source['passage_id']})")
        print(f"    {source['text'][:150]}")


def run_eval(args):
    answerer = load_pipeline(rerank=not args.no_rerank, candidates=args.candidates, model=args.model)
    answerer.k = args.k
    questions = read_jsonl("data/questions.jsonl")
    if args.limit:
        questions = questions[: args.limit]
    relevant_by_question, _ = load_hand_labels("eval/labels_to_do.csv")

    evaluator = AnswerEvaluator(answerer, args.pause)
    rows = evaluator.run(questions, relevant_by_question)
    summary = evaluator.summarise(rows)
    write_answer_results(rows, summary, args.out)
    print(json.dumps(summary, indent=2))


def run_rescore(args):
    summary = rescore(args.out, read_jsonl("data/questions.jsonl"))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)

    ask = commands.add_parser("ask")
    ask.add_argument("question")
    ask.set_defaults(run=run_ask)

    evaluate = commands.add_parser("eval")
    evaluate.add_argument("--limit", type=int, default=0)
    evaluate.add_argument("--pause", type=float, default=0)
    evaluate.add_argument("--model", default=DEFAULT_MODEL)
    evaluate.add_argument("--k", type=int, default=5)
    evaluate.add_argument("--candidates", type=int, default=20)
    evaluate.add_argument("--no-rerank", action="store_true")
    evaluate.add_argument("--out", default="results")
    evaluate.set_defaults(run=run_eval)

    again = commands.add_parser("rescore")
    again.add_argument("--out", default="results")
    again.set_defaults(run=run_rescore)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
