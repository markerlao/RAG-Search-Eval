import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st

from rag.answer import Answerer, load_passages, load_retriever
from rag.data import read_jsonl
from rag.labels import LabelSheet
from rag.llm import GeminiClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def repo_path(*parts):
    return os.path.join(ROOT, *parts)


@st.cache_resource(show_spinner="Loading models...")
def load_search():
    return load_retriever(repo_path("index")), load_passages(repo_path("data", "corpus.jsonl"))


@st.cache_data
def load_questions():
    return read_jsonl(repo_path("data", "questions.jsonl"))


# cached so reruns of the page don't pay for the same question again
@st.cache_data(show_spinner="Writing the answer...")
def get_answer(question):
    retriever, passages = load_search()
    return Answerer(retriever, GeminiClient(), passages).answer(question)


def has_key():
    if not os.environ.get("GEMINI_API_KEY"):
        # st.secrets throws if there is no secrets file at all
        try:
            os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
        except (FileNotFoundError, KeyError):
            return False
    return bool(os.environ.get("GEMINI_API_KEY"))


def escape(text):
    # streamlit reads $...$ as maths and these articles talk about money a lot
    return text.replace("$", "\\$")


def show_answer(question):
    st.subheader("Answer")
    if not has_key():
        st.info("Answers need GEMINI_API_KEY, showing retrieval only.")
        return
    try:
        result = get_answer(question)
    except Exception as error:  # noqa: BLE001
        # still want the retrieval table when the api is down or out of quota
        st.error(f"Could not get an answer: {error}")
        return

    st.markdown(escape(result["answer"]))
    cited = [s for s in result["sources"] if s["passage_id"] in result["cited_passage_ids"]]
    if cited:
        st.markdown("**Sources**")
    for source in cited:
        with st.expander(f"[{source['n']}] {source['title']}"):
            st.markdown(escape(source["text"]))
    tokens = result["input_tokens"] + result["output_tokens"] + result["thinking_tokens"]
    st.caption(
        f"{result['total_ms'] / 1000:.1f} s total · {tokens} tokens · ${result['cost_usd']:.5f}"
    )


def show_reranking(question, gold):
    st.subheader("Before and after reranking")
    retriever, passages = load_search()
    before = retriever.retriever.search(question, 5)
    after = retriever.search(question, 5)

    rows = []
    for rank, (old, new) in enumerate(zip(before, after), 1):
        row = {"rank": rank}
        for name, (pid, score, _) in (("vector search", old), ("reranked", new)):
            passage = passages[pid]
            row[name] = f"{passage['title']}: {passage['text'][:80]}"
            row[f"{name} score"] = round(score, 3)
            if gold:
                row[f"{name} ✓"] = "✓" if pid == gold else ""
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if gold:
        st.caption("✓ marks the paragraph this question was written from.")


def read_result(name):
    path = repo_path("results", name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def show_overall():
    compare = read_result("rerank_compare.json")
    answers = read_result("answer_eval.json")
    if not compare and not answers:
        return
    st.subheader("Overall results")
    if compare:
        rows = []
        for name, metric in compare["metrics"].items():
            rows.append(
                {"metric": name, "vector search": metric["before"], "reranked": metric["after"]}
            )
        st.caption(f"Retrieval on {compare['questions']} questions")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    if answers:
        st.caption(f"Answers from {answers['model']} on {answers['questions']} questions")
        columns = st.columns(4)
        columns[0].metric("Contains answer", f"{answers['contains_answer']['mean']:.0%}")
        columns[1].metric("Cites relevant", f"{answers['cited_relevant']['mean']:.0%}")
        columns[2].metric("Refused", f"{answers['refused']['mean']:.0%}")
        columns[3].metric("Median time", f"{answers['latency_ms']['total']['median'] / 1000:.1f} s")


def main():
    st.set_page_config(page_title="Search viral streamer articles", layout="wide")
    st.title("Search viral streamer articles")
    st.caption(
        "Wikipedia articles on IShowSpeed, xQc, Kai Cenat, Logan Paul, Jake Paul and RiceGum."
    )

    questions = load_questions()
    examples = LabelSheet(None, None, n_questions=8).pick_questions(questions)
    example = st.selectbox("Example questions", [q["question"] for q in examples])
    linked = st.query_params.get("q", "")
    typed = st.text_input("Or type your own", value=linked)
    clicked = st.button("Search")
    question = typed.strip() or example
    if not (clicked or linked):
        return

    gold = None
    for row in questions:
        if row["question"] == question:
            gold = row["passage_id"]
    show_answer(question)
    show_reranking(question, gold)
    show_overall()


main()
