import argparse
import re
import statistics

from rag.data import read_jsonl, write_jsonl


class Chunker:
    def __init__(self, max_words=120, overlap=30):
        if max_words < 1 or overlap < 0 or overlap >= max_words:
            raise ValueError("need max_words >= 1 and 0 <= overlap < max_words")
        self.max_words = max_words
        self.overlap = overlap

    def chunk_passage(self, passage):
        text = passage["text"]
        # keep char offsets so we can tell later if a chunk holds the answer
        words = [match.span() for match in re.finditer(r"\S+", text)]
        chunks = []
        first = 0
        while first < len(words):
            window = words[first : first + self.max_words]
            start = window[0][0]
            end = window[-1][1]
            chunks.append(
                {
                    "id": f"{passage['id']}_c{len(chunks)}",
                    "passage_id": passage["id"],
                    "title": passage["title"],
                    "text": text[start:end],
                    "start": start,
                    "end": end,
                }
            )
            # otherwise we'd get a last window that is only overlap
            if first + self.max_words >= len(words):
                break
            first += self.max_words - self.overlap
        return chunks

    def chunk_corpus(self, passages):
        chunks = []
        for passage in passages:
            chunks.extend(self.chunk_passage(passage))
        return chunks


def chunk_has_answer(chunk, answer):
    end = answer["start"] + len(answer["text"])
    return chunk["start"] <= answer["start"] and end <= chunk["end"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/corpus.jsonl")
    parser.add_argument("--out", default="data/chunks.jsonl")
    parser.add_argument("--max-words", type=int, default=120)
    parser.add_argument("--overlap", type=int, default=30)
    args = parser.parse_args()

    passages = read_jsonl(args.corpus)
    chunks = Chunker(args.max_words, args.overlap).chunk_corpus(passages)
    write_jsonl(chunks, args.out)

    per_passage = {}
    for chunk in chunks:
        per_passage[chunk["passage_id"]] = per_passage.get(chunk["passage_id"], 0) + 1
    words = [len(chunk["text"].split()) for chunk in chunks]

    print(f"passages: {len(passages)}")
    print(f"chunks: {len(chunks)}")
    print(f"passages split into 2+ chunks: {sum(n > 1 for n in per_passage.values())}")
    print(f"max chunks for one passage: {max(per_passage.values(), default=0)}")
    print(f"words per chunk: median {statistics.median(words):g} max {max(words)}")


if __name__ == "__main__":
    main()
