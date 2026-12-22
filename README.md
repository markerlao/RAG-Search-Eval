# RAG-Search-Eval

A small retrieval-augmented QA pipeline that I measure instead of eyeballing: vector search, then a cross-encoder reranker, scored with recall@k and MRR that I compute myself.

Status: day 1 of 5. The corpus, the question set and the Gemini client are in. Chunking, embeddings, the eval harness and reranking come next.

## Data

The corpus and questions come from the [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) dev set, pinned to commit `eee5fdb` of [rajpurkar/SQuAD-explorer](https://github.com/rajpurkar/SQuAD-explorer).

| File | What's in it |
|---|---|
| `data/corpus.jsonl` | 1,204 passages: every paragraph of the 35 Wikipedia articles in the dev set |
| `data/questions.jsonl` | 120 answerable questions, 3 or 4 per article, sampled with seed 22 |

Each question keeps the SQuAD id, the passage it was written from (`passage_id`) and its answer spans. That passage is the starting gold label. Another passage can also answer a question, so about 30 questions will get hand labels as well.

I picked SQuAD because the questions were written by people, every one has a known source paragraph, and the license allows redistribution. The catch is that SQuAD questions often reuse words from their paragraph, which makes retrieval easier than it would be on real user questions.

To rebuild the files:

```
python -m rag.data
```

It downloads the pinned dev set and prints counts per article. The files in `data/` are derived from SQuAD and stay under CC BY-SA 4.0.

## Run it

```
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

Tests never call Gemini. `rag/llm.py` takes a fake client in tests, and it only needs `GEMINI_API_KEY` when it talks to the real API. Each call records tokens and seconds so I can report latency and cost per query later.

## Credits

- [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) for the reranking and evaluation techniques. It uses a custom non-commercial license, so I only borrow ideas and no code is copied.
- [explodinggradients/ragas](https://github.com/explodinggradients/ragas) (Apache-2.0) for evaluation ideas.
- [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) by Rajpurkar et al. (CC BY-SA 4.0) for the passages and questions.

Built with AI coding assistance. The design decisions below are mine.

## Decisions & what I'd change

<!-- Write this yourself, 150-250 words. Some prompts:
- Why SQuAD instead of a corpus closer to real work (docs, filings, tickets)?
- What counts as "relevant" for a question: the SQuAD paragraph only, or any passage that fully answers it?
- Why sample questions round-robin across articles instead of at random?
- Why record tokens and latency on every LLM call from day 1?
- What would you change if the questions came from real users?
-->
