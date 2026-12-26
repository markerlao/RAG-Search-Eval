import functools
import os
import threading

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel

from rag.answer import load_pipeline

app = FastAPI(title="RAG-Search-Eval")

# ponytail: one request at a time because k and llm.calls live on the shared answerer,
# give each request its own Answerer if this ever needs real traffic
lock = threading.Lock()


class Question(BaseModel):
    question: str
    k: int = 5


@functools.lru_cache(maxsize=1)
def cached_pipeline():
    return load_pipeline()


def get_answerer():
    if not os.environ.get("GEMINI_API_KEY"):
        raise HTTPException(503, "GEMINI_API_KEY is not set on the server, answers are unavailable")
    return cached_pipeline()


# module level so the call isn't sitting in an argument default
answerer_dependency = Depends(get_answerer)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question, answerer=answerer_dependency):
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "question is empty")
    with lock:
        answerer.k = min(max(body.k, 1), 10)
        return answerer.answer(question)
