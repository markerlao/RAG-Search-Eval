import os
import time

# 2.5 flash got switched off for new keys (404 on 26 Dec), the error pointed here
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# USD per 1M tokens, gemini-3.5-flash-lite paid tier list price checked 26 Dec 2026,
# thinking tokens counted as output
PRICE_PER_M_INPUT = 0.30
PRICE_PER_M_OUTPUT = 2.50


def call_cost(call):
    output = call["output_tokens"] + call["thinking_tokens"]
    return (call["input_tokens"] * PRICE_PER_M_INPUT + output * PRICE_PER_M_OUTPUT) / 1e6


class GeminiClient:
    def __init__(
        self, model=DEFAULT_MODEL, client=None, retries=3, retry_wait=20, sleep=time.sleep
    ):
        if client is None:
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY is not set, export it before using GeminiClient")
            # imported late so tests don't need the sdk or a key
            from google import genai

            client = genai.Client(api_key=key)
        self.client = client
        self.model = model
        self.retries = retries
        self.retry_wait = retry_wait
        self.sleep = sleep
        # one entry per call, needed later to report latency and cost per query
        self.calls = []

    def generate(self, prompt):
        attempt = 0
        while True:
            start = time.perf_counter()
            try:
                response = self.client.models.generate_content(model=self.model, contents=prompt)
                break
            except Exception as error:
                attempt += 1
                # a 404 or a bad key won't fix itself, only rate limits and server errors are worth a wait
                code = getattr(error, "code", None)
                if attempt > self.retries or (code and 400 <= code < 500 and code != 429):
                    raise
                # free tier throws 429 when we go too fast, waiting a bit longer each time helps
                self.sleep(self.retry_wait * attempt)
        seconds = time.perf_counter() - start

        usage = response.usage_metadata
        self.calls.append(
            {
                "input_tokens": getattr(usage, "prompt_token_count", None) or 0,
                "output_tokens": getattr(usage, "candidates_token_count", None) or 0,
                "thinking_tokens": getattr(usage, "thoughts_token_count", None) or 0,
                "seconds": seconds,
            }
        )
        return response.text or ""
