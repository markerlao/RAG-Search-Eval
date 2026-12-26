from types import SimpleNamespace

import pytest

from rag.llm import DEFAULT_MODEL, GeminiClient, call_cost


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
    usage = SimpleNamespace(prompt_token_count=7, candidates_token_count=3, thoughts_token_count=5)
    llm = GeminiClient(client=FakeClient("answer", usage))

    assert llm.generate("question") == "answer"
    assert len(llm.calls) == 1
    assert llm.calls[0]["input_tokens"] == 7
    assert llm.calls[0]["output_tokens"] == 3
    assert llm.calls[0]["thinking_tokens"] == 5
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
    assert llm.calls[0]["thinking_tokens"] == 0


class FlakyModels:
    def __init__(self, failures):
        self.failures = failures
        self.attempts = 0

    def generate_content(self, model, contents):
        self.attempts += 1
        if self.attempts <= self.failures:
            raise ConnectionError("429")
        return SimpleNamespace(text="ok", usage_metadata=None)


def test_retries_then_succeeds():
    waits = []
    client = SimpleNamespace(models=FlakyModels(2))
    llm = GeminiClient(client=client, retry_wait=20, sleep=waits.append)
    assert llm.generate("question") == "ok"
    assert waits == [20, 40]
    assert len(llm.calls) == 1


def test_gives_up_after_last_retry():
    waits = []
    models = FlakyModels(10)
    llm = GeminiClient(client=SimpleNamespace(models=models), retries=3, sleep=waits.append)
    with pytest.raises(ConnectionError):
        llm.generate("question")
    assert models.attempts == 4
    assert waits == [20, 40, 60]
    assert llm.calls == []


def test_call_cost():
    call = {"input_tokens": 1_000_000, "output_tokens": 400_000, "thinking_tokens": 600_000}
    assert call_cost(call) == pytest.approx(0.30 + 2.50)


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiClient()


class CodedError(Exception):
    def __init__(self, code):
        super().__init__(str(code))
        self.code = code


class AlwaysFails:
    def __init__(self, code):
        self.code = code
        self.tries = 0

    def generate_content(self, model, contents):
        self.tries += 1
        raise CodedError(self.code)


@pytest.mark.parametrize("code, tries", [(404, 1), (400, 1), (429, 4), (503, 4)])
def test_only_retries_errors_that_can_clear(code, tries):
    models = AlwaysFails(code)
    llm = GeminiClient(client=SimpleNamespace(models=models), retries=3, sleep=lambda s: None)
    with pytest.raises(CodedError):
        llm.generate("q")
    assert models.tries == tries
