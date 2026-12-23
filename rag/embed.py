import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def chunk_text(chunk):
    # title in front because many squad paragraphs never repeat the article name
    return f"{chunk['title']}. {chunk['text']}"


class Embedder:
    def __init__(self, model_name=DEFAULT_MODEL, model=None):
        if model is None:
            # imported late so tests don't need torch
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
        self.model = model
        self.model_name = model_name

    def embed(self, texts, batch_size=64):
        vectors = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text):
        return self.embed([text])[0]

    def count_truncated(self, texts):
        # the model silently cuts anything past max_seq_length, so we want to know it's 0
        limit = self.model.max_seq_length
        return sum(len(self.model.tokenizer(text)["input_ids"]) > limit for text in texts)
