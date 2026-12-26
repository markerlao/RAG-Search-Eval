# RAG-Search-Eval

A small retrieval-augmented QA pipeline that I measure instead of eyeballing: vector search, then a cross-encoder reranker, scored with recall@k and MRR that I compute myself.

Status: day 4 of 5. The search runs over Wikipedia articles about six viral streamers and YouTubers. Corpus, questions, chunking, the vector index, the retrieval eval and the cross-encoder reranker are in. Answer generation with Gemini comes next.

## Data

The corpus is the English Wikipedia articles on six streamers and YouTubers: IShowSpeed, xQc, Kai Cenat, Logan Paul, Jake Paul and RiceGum.

| File | What's in it |
|---|---|
| `data/corpus.jsonl` | 234 passages, one per paragraph, with the article title and section name |
| `data/sources.json` | page id, revision id, revision time and URL for each article |
| `data/questions.jsonl` | 120 questions, each written from one paragraph, with its answer span |

`rag/wiki.py` pulls the plain text of each article from the MediaWiki API and splits it into paragraphs. It drops the reference, external link and see-also sections, and any line under 20 words, since those are mostly captions. Passages per article: Jake Paul 84, IShowSpeed 44, Logan Paul 43, Kai Cenat 24, xQc 23, RiceGum 16. The API only serves the current version of a page, so the committed `data/corpus.jsonl` is the pinned copy, and `data/sources.json` records which revision it came from (fetched 26 Dec 2026). The manual `build-corpus` workflow rebuilds it. Locally:

```
python -m rag.wiki
```

Questions per person: IShowSpeed 24, Jake Paul 28, Logan Paul 24, xQc 16, Kai Cenat 16, RiceGum 12. No paragraph is used twice. The answer is a short phrase (a name, date, place or number) that appears word for word in the paragraph, and that paragraph is the starting gold label. Questions are worded the way someone would type them into a search box, mostly with the person's name, and they skip sexual assault, suicide, health and racism allegations. The questions were drafted with AI assistance from the article text, and `tests/test_question_set.py` checks every answer span against its paragraph.

The six articles overlap a lot: two brothers who both box, four streamers who share the same Twitch, Kick and YouTube vocabulary. That makes for close distractors, which is what a reranker should help with. Another paragraph can also answer some questions (the same fight or deal shows up in both Pauls' articles), so 30 questions get hand labels as well.

The articles are CC BY-SA 4.0, and so are the files in `data/` derived from them.

## Chunks and the vector index

Passages are split into windows of up to 120 words with 30 words of overlap (`rag/chunking.py`). Each chunk keeps its character offsets in the passage, so the eval can check whether a chunk actually contains the answer span. On this corpus that gives 286 chunks from 234 passages: 45 passages split into 2 or more chunks, at most 4 for one passage, median 69 words per chunk.

I picked 120 words because the embedding model, [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0), cuts anything past 256 word pieces without saying so. The longest passage is 308 words, so embedding whole passages would drop the end of the long ones. The build counts how many chunks still go over the limit (`truncated` in `results/index_stats.json`).

Each chunk is embedded as `"<article title>. <chunk text>"`, because many paragraphs never name the person they're about. The index is a numpy matrix of normalised vectors, and search is a dot product against every row. At under 300 chunks a full scan is fine, so there's no FAISS yet. Search returns the best k distinct passages, keeping the highest-scoring chunk for each one.

The index is built by the manual `build-index` workflow (Actions tab, Run workflow), so the vectors live in the repo and nothing else has to download the model. It commits `index/` (vectors, chunks, settings), `results/index_stats.json` and the label sheet below. Locally:

```
python -m rag.index build
python -m rag.index search "which esports team signed xQc as a content creator"
```

## Hand labels

Each question has one source paragraph, but another passage can answer it too, and a strict eval would count that as a miss. `python -m rag.labels` writes `eval/labels_to_do.csv`: 30 questions, 5 per person, with the top 5 retrieved passages for each. Fill `relevant` with 1 if the passage alone answers the question, 0 if not. Rows for the source paragraph (`is_gold` = 1) are already set to 1. The script won't overwrite the file once it exists, so labels can't get wiped by a re-run.

## Retrieval eval

`rag/evaluate.py` runs all 120 questions through the retriever, asks for the top 10 passages, and scores where the relevant ones land. A passage counts as relevant if it's the paragraph the question was written from, or if it's marked 1 in `eval/labels_to_do.csv`.

- recall@k: the share of a question's relevant passages that show up in the top k, averaged over questions. With only the source paragraph as the label, this is just "did the right paragraph make the top k".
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

Results from the `eval` workflow (run 51897021312, Actions runner CPU), 120 questions. A passage counts as relevant if it's the source paragraph, or if I marked it relevant by hand. I labelled 30 questions, 5 per person. My rule: 1 if the passage alone gives the answer, about the right person, otherwise 0. One extra relevant passage turned up (q003: a second Kai Cenat paragraph also says he joined AMP). The change column is the paired bootstrap described above.

| Metric | Vector search | + reranker | Change [95% interval] |
|---|---|---|---|
| recall@1 | 0.654 | 0.896 | +0.242 [+0.167, +0.325] |
| recall@3 | 0.846 | 0.929 | +0.083 [+0.025, +0.150] |
| recall@5 | 0.917 | 0.963 | +0.046 [+0.000, +0.092] |
| recall@10 | 0.958 | 0.983 | +0.025 [+0.000, +0.058] |
| MRR@10 | 0.763 | 0.926 | +0.163 [+0.109, +0.220] |
| Median latency per query | 6.2 ms | 464.5 ms | +458.3 ms |

The first relevant passage moved up for 34 questions, down for 4, and stayed put for 82. A relevant passage is now first for 108 of 120 questions, up from 79. Vector search has no relevant passage in its top 10 for 5 questions, and with reranking that drops to 2. The recall@5 interval now touches 0, so the gain at 5 is small next to the gains at 1 and in MRR, where reranking clearly helps. The cost is speed: scoring 20 pairs with the cross-encoder on CPU adds about half a second per query (p95 567 ms for the whole reranked search).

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
- [Wikipedia](https://en.wikipedia.org/) articles on IShowSpeed, xQc, Kai Cenat, Logan Paul, Jake Paul and RiceGum (CC BY-SA 4.0) for the passages. Revisions are listed in `data/sources.json`.

Built with AI coding assistance. The design decisions below are mine.

## Decisions & what I'd change

<!-- Write this yourself, 150-250 words. Some prompts:
- Why switch from SQuAD to articles about streamers? What got easier or harder?
- What counts as "relevant" for a question: the source paragraph only, or any passage that fully answers it?
- What changes when questions are written from the paragraph instead of by real users?
- Why record tokens and latency on every LLM call from day 1?
- Why 120-word chunks with 30 words of overlap, and why put the title in front of each chunk?
- What would you change if the questions came from real users?
- Why recall@k as "share of relevant passages found" instead of "at least one relevant passage found"? Which one matters for answering?
- Why a bootstrap interval instead of just the average, and what does a wide interval tell you?
- Why rerank 20 candidates and not 10 or 50? What does each extra candidate cost per query?
- Why rerank one chunk per passage instead of every chunk? When would that lose an answer?
- Is the extra latency from reranking worth the gain here? Where would you draw the line?
-->
