import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
# blue and orange stay apart for colour blind readers too
BLUE = "#2a78d6"
ORANGE = "#eb6834"


def load(name):
    path = ROOT / "results" / name
    if not path.exists():
        print(f"{path} is missing, skipping")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def save(fig, name):
    path = ROOT / "docs" / "img" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def rerank_chart(before, after):
    # the intervals are per run, so they come from the two eval files not the compare file
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.38
    runs = [("vector search", before, BLUE, -width / 2), ("reranked", after, ORANGE, width / 2)]
    for label, result, color, offset in runs:
        stats = [result["recall"][k] for k in ("1", "3", "5", "10")] + [result["mrr@10"]]
        means = [s["mean"] for s in stats]
        errors = [[s["mean"] - s["low"] for s in stats], [s["high"] - s["mean"] for s in stats]]
        x = [i + offset for i in range(len(stats))]
        ax.bar(x, means, width - 0.02, yerr=errors, capsize=3, color=color, label=label)
        for xi, stat in zip(x, stats):
            # above the error bar so they don't overlap
            ax.text(xi, stat["high"] + 0.015, f"{stat['mean']:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(5), ["recall@1", "recall@3", "recall@5", "recall@10", "MRR@10"])
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Retrieval on {before['questions']} questions (95% intervals)", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    clean_axes(ax)
    save(fig, "rerank.png")


def latency_chart(before, after, answers):
    labels = ["vector search", "reranked search", "LLM answer"]
    values = [
        before["latency_ms"]["median"],
        after["latency_ms"]["median"],
        answers["latency_ms"]["llm"]["median"],
    ]
    fig, ax = plt.subplots(figsize=(8, 3))
    bars = ax.barh(labels, values, color=BLUE, height=0.6)
    ax.bar_label(bars, labels=[f"{v:,.0f} ms" for v in values], padding=4)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.15)
    ax.set_title("Median latency per question")
    ax.set_xlabel("ms")
    clean_axes(ax)
    save(fig, "latency.png")


def main():
    before = load("retrieval_eval.json")
    after = load("reranked_eval.json")
    if before and after:
        rerank_chart(before, after)
    answers = load("answer_eval.json")
    if before and after and answers:
        latency_chart(before, after, answers)


if __name__ == "__main__":
    main()
