# RAG-Search-Eval

A small retrieval-augmented QA pipeline that I measure instead of eyeballing: vector search, then a cross-encoder reranker, scored with recall@k and MRR that I compute myself.

Status: day 2 of 5. Corpus, questions, chunking, embeddings and the vector index are in. The eval harness (recall@k, MRR) and the reranker come next.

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
-->
