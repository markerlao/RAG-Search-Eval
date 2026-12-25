from rag.embed import chunk_text

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


class Reranker:
    def __init__(self, model_name=DEFAULT_RERANK_MODEL, model=None):
        if model is None:
            # imported late so tests don't need torch
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name)
        self.model = model
        self.model_name = model_name

    def score(self, question, texts):
        if not texts:
            return []
        pairs = [(question, text) for text in texts]
        return [float(score) for score in self.model.predict(pairs)]


class RerankingRetriever:
    def __init__(self, retriever, reranker, candidates=20):
        self.retriever = retriever
        self.reranker = reranker
        self.candidates = candidates

    def search(self, question, k=5):
        # ponytail: only each passage's best first-stage chunk gets reranked, so an answer in a
        # different chunk can't be rescued; rerank top chunks then collapse to passages if needed
        # max so we can still return k results when k is bigger than the candidate pool
        pool = self.retriever.search(question, max(k, self.candidates))
        scores = self.reranker.score(question, [chunk_text(chunk) for _, _, chunk in pool])

        results = []
        for (pid, _, chunk), score in zip(pool, scores):
            results.append((pid, score, chunk))
        # sort is stable, so ties keep the first-stage order
        results.sort(key=lambda result: result[1], reverse=True)
        return results[:k]
