"""A fake Groq behind the real ChatGroq and groq SDK: their retries, waits and errors are what is under test."""
import json
from functools import partial

import groq
import httpx

FAST, STRONG = "openai/gpt-oss-20b", "openai/gpt-oss-120b"
DAILY = {"retry-after": "840"}  # longer than the SDK is willing to wait
PER_MINUTE = {"retry-after": "1"}
# Groq's real answer to one request above gpt-oss-20b's 8K tokens a minute (step 8, organization id replaced)
TOO_LARGE_BODY = {"error": {
    "message": ("Request too large for model `openai/gpt-oss-20b` in organization `org_123` service tier `on_demand` on "
                "tokens per minute (TPM): Limit 8000, Requested 9576, please reduce your message size and try again. "
                "Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing"),
    "type": "tokens", "code": "rate_limit_exceeded"}}


class FakeGroq:
    """limits: for each model, the headers of the 429s it answers first (a list), or of every answer (a dict)."""

    def __init__(self, too_large=(), **limits):
        """too_large: the models that answer 413, as Groq did live (step 8) to one request above 8K tokens a minute."""
        self.too_large = set(too_large)
        self.limits = {FAST: limits.get("fast", []), STRONG: limits.get("strong", [])}
        self.asked = []  # the model of every request, rejected ones included

    def install(self, setattr_):
        client = partial(groq.DefaultAsyncHttpxClient, transport=httpx.MockTransport(self.answer))
        setattr_(groq, "DefaultAsyncHttpxClient", client)

    def answer(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.asked.append(body["model"])
        if body["model"] in self.too_large:
            return httpx.Response(413, headers={"retry-after": "12"}, json=TOO_LARGE_BODY)
        limit = self.limits[body["model"]]
        if limit:
            headers = limit if isinstance(limit, dict) else limit.pop(0)
            return httpx.Response(429, headers=headers, json={"error": {"message": f"Rate limit for {body['model']}"}})
        if "tools" in body:
            call = {"name": "search_documents", "arguments": '{"query": "injection"}'}
            message = {"content": None, "tool_calls": [{"id": "1", "type": "function", "function": call}]}
        elif "response_format" in body:
            review = {"checks": [{"claim": 1, "support": ["1.1"], "unsupported": ""}], "missing": ""}
            grade = {"sufficient": True, "missing": ""}
            message = {"content": json.dumps(review if "Review" in json.dumps(body["response_format"]) else grade)}
        else:
            message = {"content": "Treat it as data [1]."}
        return httpx.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10}})
