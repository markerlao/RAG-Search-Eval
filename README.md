# RAG-Search-Eval

A small retrieval-augmented QA pipeline that I measure instead of eyeballing: vector search, then a cross-encoder reranker, scored with recall@k and MRR that I compute myself.

Status: day 4 of 5. Corpus, questions, chunking, the vector index, the retrieval eval and the cross-encoder reranker are in. Answer generation with Gemini comes next.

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

## Chunks and the vector index

Passages are split into windows of up to 120 words with 30 words of overlap (`rag/chunking.py`). Each chunk keeps its character offsets in the passage, so the eval can check whether a chunk actually contains the answer span. On this corpus that gives 1,823 chunks from 1,204 passages: 514 passages split into 2 or more chunks, at most 7 for one passage, median 101 words per chunk.

I picked 120 words because the embedding model, [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0), cuts anything past 256 word pieces without saying so. The longest passage is 629 words, so embedding whole passages would drop the end of the long ones. The build counts how many chunks still go over the limit (`truncated` in `results/index_stats.json`).

Each chunk is embedded as `"<article title>. <chunk text>"`, because many SQuAD paragraphs never name the article they come from. The index is a numpy matrix of normalised vectors, and search is a dot product against every row. At about 1.8k chunks a full scan is fine, so there's no FAISS yet. Search returns the best k distinct passages, keeping the highest-scoring chunk for each one.

The index is built by the manual `build-index` workflow (Actions tab, Run workflow), so the vectors live in the repo and nothing else has to download the model. It commits `index/` (vectors, chunks, settings), `results/index_stats.json` and the label sheet below. Locally:

```
python -m rag.index build
python -m rag.index search "Where did the Normans and Byzantines sign the peace treaty?"
```

## Hand labels

SQuAD marks one source paragraph per question, but another passage can answer it too, and a strict eval would count that as a miss. `python -m rag.labels` writes `eval/labels_to_do.csv`: 30 questions spread across the articles, with the top 5 retrieved passages for each. Fill `relevant` with 1 if the passage alone answers the question, 0 if not. Rows for the SQuAD paragraph (`is_squad_gold` = 1) are already set to 1. The script won't overwrite the file once it exists, so labels can't get wiped by a re-run.

## Retrieval eval

`rag/evaluate.py` runs all 120 questions through the retriever, asks for the top 10 passages, and scores where the relevant ones land. A passage counts as relevant if it's the SQuAD paragraph the question was written from, or if it's marked 1 in `eval/labels_to_do.csv`.

- recall@k: the share of a question's relevant passages that show up in the top k, averaged over questions. With only the SQuAD paragraph as the label, this is just "did the right paragraph make the top k".
- MRR@10: 1 / rank of the first relevant passage, or 0 if none is in the top 10, averaged over questions.
- Latency: wall time of one search call (embedding the question plus the scan over every chunk), per question, on CPU. The first query is run once before timing because it's slower while torch warms up.

120 questions isn't many, so each average comes with a 95% interval from a bootstrap: resample the per-question scores with replacement 2,000 times (seed 0) and take the 2.5th and 97.5th percentiles of the means.

The numbers come from the manual `eval` workflow (Actions tab, Run workflow), which commits `results/retrieval_eval.json` (averages, intervals, latency) and `results/retrieval_per_question.csv` (one row per question, handy for finding the misses). Locally, after `python -m rag.index build`:

```
python -m rag.evaluate
```

Retrieval alone makes no LLM calls, so there's no cost per query yet. That comes with answer generation on day 5.

## Reranking

The embedding model scores the question and each chunk separately, so it only sees whether they land near each other in vector space. A cross-encoder reads the question and the chunk together and gives one relevance score for the pair. That's slower, so it only runs on a short list.

`rag/rerank.py` takes the top 20 passages from vector search (the best chunk for each), scores every (question, chunk) pair with [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (Apache-2.0), and re-sorts by that score. Ties keep the vector-search order. `RerankingRetriever` has the same `search()` as the plain retriever, so the eval code runs unchanged on both.

Two limits. Only the best chunk of each passage gets rescored, so if the answer sits in a different chunk of that passage the reranker never sees it. And anything vector search ranks below 20 can't be pulled back up.

`python -m rag.evaluate --rerank` runs both pipelines on the same 120 questions in one process, so the latency numbers come from the same machine. Since every question is answered twice, the comparison bootstraps the per-question differences (reranked minus plain) instead of comparing two separate intervals. An interval for the difference that stays above 0 means the gain isn't just a few lucky questions. It writes `results/reranked_eval.json`, `results/reranked_per_question.csv` and `results/rerank_compare.json`. The manual `eval` workflow now runs with `--rerank`.

Results from the `eval` workflow (run 51786549260, Actions runner CPU), 120 questions, SQuAD paragraph as the only label (0 hand-labelled yet). The delta interval is the paired bootstrap described above.

| Metric | Vector search | + reranker | Change [95% interval] |
|---|---|---|---|
| recall@1 | 0.658 | 0.900 | +0.242 [+0.167, +0.325] |
| recall@3 | 0.842 | 0.950 | +0.108 [+0.042, +0.175] |
| recall@5 | 0.908 | 0.967 | +0.058 [+0.008, +0.117] |
| recall@10 | 0.975 | 0.967 | -0.008 [-0.042, +0.017] |
| MRR@10 | 0.761 | 0.925 | +0.164 [+0.108, +0.225] |
| Median latency per query | 18.3 ms | 468.2 ms | +448.7 ms |

The first relevant passage moved up for 32 questions, down for 3, and stayed put for 85. The right paragraph is now first for 108 of 120 questions. The cost is speed: scoring 20 pairs with the cross-encoder on CPU adds about 0.45 s per query (p95 588 ms for the whole reranked search). recall@10 dipped by one question, and its interval includes 0, so the reranker mostly reorders what vector search already found.

One catch for later: the hand-label sheet was built from vector search's top 5. If the reranker lifts a passage that also answers the question from lower down, nobody labelled it, so it counts as a miss.

## Run it

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

Tests never call Gemini or download a model. `rag/llm.py` takes a fake client in tests and only needs `GEMINI_API_KEY` for the real API. The embedding tests use a small hashed bag-of-words model instead of MiniLM. Each Gemini call records tokens and seconds so I can report latency and cost per query later.

## Credits

- [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) for the reranking and evaluation techniques. It uses a custom non-commercial license, so I only borrow ideas and no code is copied.
- [explodinggradients/ragas](https://github.com/explodinggradients/ragas) (Apache-2.0) for evaluation ideas.
- [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0) for the embeddings.
- [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (Apache-2.0) for reranking.
- [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) by Rajpurkar et al. (CC BY-SA 4.0) for the passages and questions.

Built with AI coding assistance. The design decisions below are mine.

## Decisions & what I'd change

<!-- Write this yourself, 150-250 words. Some prompts:
- Why SQuAD instead of a corpus closer to real work (docs, filings, tickets)?
- What counts as "relevant" for a question: the SQuAD paragraph only, or any passage that fully answers it?
- Why sample questions round-robin across articles instead of at random?
- Why record tokens and latency on every LLM call from day 1?
- Why 120-word chunks with 30 words of overlap, and why put the title in front of each chunk?
- What would you change if the questions came from real users?
- Why recall@k as "share of relevant passages found" instead of "at least one relevant passage found"? Which one matters for answering?
- Why a bootstrap interval instead of just the average, and what does a wide interval tell you?
- Why rerank 20 candidates and not 10 or 50? What does each extra candidate cost per query?
- Why rerank one chunk per passage instead of every chunk? When would that lose an answer?
- Is the extra latency from reranking worth the gain here? Where would you draw the line?
-->
