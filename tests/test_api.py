import pytest
from fastapi.testclient import TestClient
from test_answer import make_answerer

from api.main import app, get_answerer


@pytest.fixture
def answerer():
    fake = make_answerer()
    app.dependency_overrides[get_answerer] = lambda: fake
    yield fake
    app.dependency_overrides.clear()


def test_health():
    assert TestClient(app).get("/health").json() == {"status": "ok"}


def test_ask(answerer):
    response = TestClient(app).post("/ask", json={"question": "which label?"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Warner Records [1]"
    assert response.json()["cited_passage_ids"] == ["a"]


@pytest.mark.parametrize("k, used", [(0, 1), (3, 3), (50, 10)])
def test_k_is_clamped(answerer, k, used):
    TestClient(app).post("/ask", json={"question": "q", "k": k})
    assert answerer.retriever.asked[-1] == ("q", used)


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "   "}])
def test_blank_question(answerer, body):
    assert TestClient(app).post("/ask", json=body).status_code == 422


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    response = TestClient(app).post("/ask", json={"question": "q"})
    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]
