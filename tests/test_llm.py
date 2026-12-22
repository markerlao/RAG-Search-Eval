from types import SimpleNamespace

import pytest

from rag.llm import DEFAULT_MODEL, GeminiClient


class FakeModels:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def generate_content(self, model, contents):
        self.requests.append((model, contents))
        return self.response


class FakeClient:
    def __init__(self, text="hi", usage=None):
        self.models = FakeModels(SimpleNamespace(text=text, usage_metadata=usage))


def test_generate_returns_text_and_records_call():
    usage = SimpleNamespace(prompt_token_count=7, candidates_token_count=3)
    llm = GeminiClient(client=FakeClient("answer", usage))

    assert llm.generate("question") == "answer"
    assert len(llm.calls) == 1
    assert llm.calls[0]["input_tokens"] == 7
    assert llm.calls[0]["output_tokens"] == 3
    assert llm.calls[0]["seconds"] >= 0


@pytest.mark.parametrize("model", [DEFAULT_MODEL, "some-other-model"])
def test_model_name_passed_through(model):
    fake = FakeClient()
    GeminiClient(model=model, client=fake).generate("question")
    assert fake.models.requests == [(model, "question")]


def test_missing_usage_and_text():
    llm = GeminiClient(client=FakeClient(text=None, usage=None))
    assert llm.generate("question") == ""
    assert llm.calls[0]["input_tokens"] == 0
    assert llm.calls[0]["output_tokens"] == 0


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiClient()
