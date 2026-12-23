import argparse
import json
import time
from pathlib import Path

import numpy as np

from rag.chunking import Chunker
from rag.data import read_jsonl, write_jsonl
from rag.embed import Embedder, chunk_text


class VectorIndex:
    def __init__(self, vectors, chunks):
        if len(vectors) != len(chunks):
            raise ValueError(f"{len(vectors)} vectors but {len(chunks)} chunks")
        self.vectors = vectors
        self.chunks = chunks

    def scores(self, query_vec):
        # rows are normalised, so the dot product is the cosine
        return self.vectors @ query_vec

    def top_chunks(self, query_vec, k):
        scores = self.scores(query_vec)
        # stable sort so ties keep row order and results don't flip between runs
        rows = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in rows]

    def top_passages(self, query_vec, k):
        # ponytail: brute-force scan of every chunk, fine for ~1.8k chunks;
        # switch to FAISS/ANN if the corpus gets into the 100k+ range
        scores = self.scores(query_vec)
        results = []
        seen = set()
        for i in np.argsort(-scores, kind="stable"):
            if len(results) >= k:
                break
            chunk = self.chunks[i]
            if chunk["passage_id"] not in seen:
                seen.add(chunk["passage_id"])
                results.append((chunk["passage_id"], float(scores[i]), chunk))
        return results

    def save(self, folder, meta):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "embeddings.npy", self.vectors)
        write_jsonl(self.chunks, folder / "chunks.jsonl")
        with open(folder / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        vectors = np.load(folder / "embeddings.npy")
        chunks = read_jsonl(folder / "chunks.jsonl")
        with open(folder / "meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        return cls(vectors, chunks), meta


class Retriever:
    def __init__(self, index, embedder):
        self.index = index
        self.embedder = embedder

    def search(self, question, k=5):
        return self.index.top_passages(self.embedder.embed_query(question), k)

    def search_chunks(self, question, k=5):
        return self.index.top_chunks(self.embedder.embed_query(question), k)


def build_index(passages, chunker, embedder):
    chunks = chunker.chunk_corpus(passages)
    texts = [chunk_text(chunk) for chunk in chunks]

    start = time.perf_counter()
    vectors = embedder.embed(texts)
    seconds = time.perf_counter() - start

    stats = {
        "model": embedder.model_name,
        "max_words": chunker.max_words,
        "overlap": chunker.overlap,
        "passages": len(passages),
        "chunks": len(chunks),
        "dim": vectors.shape[1],
        "truncated": embedder.count_truncated(texts),
        "embed_seconds": round(seconds, 2),
    }
    return VectorIndex(vectors, chunks), stats


def run_build(args):
    chunker = Chunker(args.max_words, args.overlap)
    index, stats = build_index(read_jsonl(args.corpus), chunker, Embedder())
    index.save(args.out, stats)

    path = Path(args.stats)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


def run_search(args):
    index, meta = VectorIndex.load(args.index)
    retriever = Retriever(index, Embedder(meta["model"]))
    for rank, (pid, score, chunk) in enumerate(retriever.search(args.question, args.k), 1):
        print(f"{rank}. {score:.3f} {pid} {chunk['title']}")
        print(f"   {chunk['text'][:150]}")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)

    build = commands.add_parser("build")
    build.add_argument("--corpus", default="data/corpus.jsonl")
    build.add_argument("--out", default="index")
    build.add_argument("--max-words", type=int, default=120)
    build.add_argument("--overlap", type=int, default=30)
    build.add_argument("--stats", default="results/index_stats.json")
    build.set_defaults(run=run_build)

    search = commands.add_parser("search")
    search.add_argument("question")
    search.add_argument("--index", default="index")
    search.add_argument("--k", type=int, default=5)
    search.set_defaults(run=run_search)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
