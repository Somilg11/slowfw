"""Protocol-neutral LLM provider abstraction with zero runtime dependencies.

Defines clean message/tool/response types plus:

* :class:`MockLLMProvider` -- deterministic scripted provider for tests & evals.
* :class:`GeminiProvider` -- stdlib ``urllib`` client for the Google Gemini API.
* :class:`OpenAICompatibleProvider` -- stdlib ``urllib`` client supporting
  OpenAI, Azure OpenAI, vLLM, Ollama, Groq, LiteLLM, and any compatible API,
  including streaming SSE token deltas.
* :class:`TokenBudget` -- token accounting and budget enforcement helpers.
* :class:`ClaudeProvider` -- Anthropic Claude API provider.
* :class:`OllamaProvider` -- Ollama local LLM provider.
* :class:`LlamaProvider` -- Meta Llama provider.
* :class:`MistralProvider` -- Mistral AI provider.
* :class:`CohereProvider` -- Cohere provider.
* :class:`GroqProvider` -- Groq provider.
* :class:`DeepSeekProvider` -- DeepSeek provider.

This module is the single source of truth for provider implementations.
"""

from __future__ import annotations

import json
import os
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Iterator, Optional, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Message / tool / response types
# ---------------------------------------------------------------------------


@dataclass
class Message:
    """A single message in a conversation."""

    role: str
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    name: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    """A request from the LLM to invoke a tool."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    """The result of a tool invocation."""

    tool_call_id: str
    content: str
    is_error: bool = False


@dataclass
class LLMResponse:
    """Response from an LLM provider."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    raw: Any = None
    finish_reason: Optional[str] = None


@dataclass
class TokenBudget:
    """Token accounting and budget enforcement."""

    max_tokens: int = 4096
    used_tokens: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_tokens - self.used_tokens)

    def consume(self, tokens: int) -> bool:
        if tokens > self.remaining:
            return False
        self.used_tokens += tokens
        return True

    def reset(self) -> None:
        self.used_tokens = 0


# ---------------------------------------------------------------------------
# Provider protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol for LLM providers."""

    def complete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        ...

    async def acomplete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        ...

    def stream(self, messages: list[Message], **kwargs: Any) -> Iterator[str]:
        ...

    async def astream(self, messages: list[Message], **kwargs: Any) -> AsyncIterator[str]:
        ...


# ---------------------------------------------------------------------------
# Mock provider
# ---------------------------------------------------------------------------


class MockLLMProvider:
    """Deterministic scripted provider for tests and evals."""

    def __init__(self, responses: Optional[list[LLMResponse]] = None) -> None:
        self._responses = list(responses or [])
        self._index = 0
        self.call_count = 0

    def complete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        self.call_count += 1
        if self._index < len(self._responses):
            resp = self._responses[self._index]
            self._index += 1
            return resp
        return LLMResponse(content="")

    async def acomplete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        return self.complete(messages, **kwargs)

    def stream(self, messages: list[Message], **kwargs: Any) -> Iterator[str]:
        resp = self.complete(messages, **kwargs)
        yield resp.content

    async def astream(self, messages: list[Message], **kwargs: Any) -> AsyncIterator[str]:
        resp = self.complete(messages, **kwargs)
        yield resp.content


# ---------------------------------------------------------------------------
# Gemini provider
# ---------------------------------------------------------------------------


class GeminiProvider:
    """Stdlib urllib client for the Google Gemini API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-1.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = model
        self.base_url = base_url.rstrip("/")

    def _build_request(self, messages: list[Message], **kwargs: Any) -> dict[str, Any]:
        contents = []
        for msg in messages:
            role = "user" if msg.role in ("user", "system") else "model"
            parts = []
            if msg.content:
                parts.append({"text": msg.content})
            for tc in msg.tool_calls:
                parts.append({"functionCall": {"name": tc["name"], "args": tc.get("arguments", {})}})
            for tr in msg.tool_results:
                parts.append({"functionResponse": {"name": tr.get("name", ""), "response": {"result": tr.get("content", "")}}})
            contents.append({"role": role, "parts": parts})
        body: dict[str, Any] = {"contents": contents}
        if "tools" in kwargs:
            body["tools"] = kwargs["tools"]
        if "response_mime_type" in kwargs:
            body.setdefault("generationConfig", {})["responseMimeType"] = kwargs["response_mime_type"]
        if "response_schema" in kwargs:
            body.setdefault("generationConfig", {})["responseSchema"] = kwargs["response_schema"]
        return body

    def _parse_response(self, data: dict[str, Any]) -> LLMResponse:
        candidates = data.get("candidates", [])
        content = ""
        tool_calls: list[ToolCall] = []
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            for part in parts:
                if "text" in part:
                    content += part["text"]
                elif "functionCall" in part:
                    fc = part["functionCall"]
                    tool_calls.append(ToolCall(id=fc.get("id", ""), name=fc["name"], arguments=fc.get("args", {})))
        usage_meta = data.get("usageMetadata", {})
        usage = {
            "prompt_tokens": usage_meta.get("promptTokenCount", 0),
            "completion_tokens": usage_meta.get("candidatesTokenCount", 0),
            "total_tokens": usage_meta.get("totalTokenCount", 0),
        }
        finish_reason = candidates[0].get("finishReason") if candidates else None
        return LLMResponse(content=content, tool_calls=tool_calls, usage=usage, raw=data, finish_reason=finish_reason)

    def complete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        body = self._build_request(messages, **kwargs)
        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read())
        return self._parse_response(data)

    async def acomplete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.complete(messages, **kwargs))

    def stream(self, messages: list[Message], **kwargs: Any) -> Iterator[str]:
        body = self._build_request(messages, **kwargs)
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent?key={self.api_key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req) as resp:
            for line in resp:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    candidates = data.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        for part in parts:
                            if "text" in part:
                                yield part["text"]
                except json.JSONDecodeError:
                    continue

    async def astream(self, messages: list[Message], **kwargs: Any) -> AsyncIterator[str]:
        import asyncio
        for chunk in self.stream(messages, **kwargs):
            yield chunk
            await asyncio.sleep(0)
