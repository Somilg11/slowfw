"""Protocol-neutral LLM provider abstraction with zero runtime dependencies.

Defines clean message/tool/response types plus:

* :class:`MockLLMProvider` -- deterministic scripted provider for tests & evals.
* :class:`OpenAICompatibleProvider` -- stdlib ``urllib`` client supporting
  OpenAI, Azure OpenAI, vLLM, Ollama, Groq, LiteLLM, and any compatible API,
  including streaming SSE token deltas.
* :class:`TokenBudget` -- hard ceilings on token usage and step counts.
"""

from __future__ import annotations

import email.utils
import http.client
import json
import logging
import math
import os
import random
import threading
import time
import typing as t
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..concurrency import run_in_threadpool
from ..exceptions import ConfigurationError, SlowAPIError
from ..sse import parse_sse_lines

__all__ = [
    "LLMChunk",
    "LLMProvider",
    "LLMProviderError",
    "LLMResponse",
    "Message",
    "MockLLMProvider",
    "OpenAICompatibleProvider",
    "RetryLLMProvider",
    "RetryableLLMProviderError",
    "TokenBudget",
    "ToolCall",
    "Usage",
]


class LLMProviderError(SlowAPIError):
    """Raised when an upstream LLM provider fails or exceeds a budget."""


@dataclass(slots=True)
class Usage:
    """Token consumption reported by a provider."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(slots=True)
class ToolCall:
    """A tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, t.Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, t.Any]:
        return {
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments,
        }


@dataclass(slots=True)
class Message:
    """A single chat message in provider-neutral form."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    metadata: dict[str, t.Any] = field(default_factory=dict)

    def to_openai_dict(self) -> dict[str, t.Any]:
        payload: dict[str, t.Any] = {"role": self.role, "content": self.content}
        if self.name:
            payload["name"] = self.name
        if self.tool_call_id:
            payload["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in self.tool_calls
            ]
        return payload

    def to_dict(self) -> dict[str, t.Any]:
        data: dict[str, t.Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            data["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            data["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            data["name"] = self.name
        if self.metadata:
            data["metadata"] = self.metadata
        return data


@dataclass(slots=True)
class LLMResponse:
    """Result of one LLM completion call."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    raw: t.Any = None

    def to_message(self) -> Message:
        return Message(
            role="assistant",
            content=self.content,
            tool_calls=list(self.tool_calls),
        )


@dataclass(slots=True)
class LLMChunk:
    """A single streamed delta from an LLM provider."""

    delta: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: Usage | None = None


@dataclass
class TokenBudget:
    """Enforce hard token ceilings across an agent run or request."""

    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None
    used: Usage = field(default_factory=Usage)

    def record(self, usage: Usage) -> None:
        self.used = self.used + usage
        if self.max_input_tokens is not None and self.used.input_tokens > self.max_input_tokens:
            raise LLMProviderError(
                f"Input token budget exceeded ({self.used.input_tokens} > {self.max_input_tokens})"
            )
        if self.max_output_tokens is not None and self.used.output_tokens > self.max_output_tokens:
            raise LLMProviderError(
                f"Output token budget exceeded ({self.used.output_tokens} > {self.max_output_tokens})"
            )
        if self.max_total_tokens is not None and self.used.total_tokens > self.max_total_tokens:
            raise LLMProviderError(
                f"Total token budget exceeded ({self.used.total_tokens} > {self.max_total_tokens})"
            )


@t.runtime_checkable
class LLMProvider(t.Protocol):
    """Minimal contract for any generative model backend."""

    def complete(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> LLMResponse: ...


class MockLLMProvider:
    """Deterministic provider for local development, tests, and agent evals.

    Pass either a sequence of scripted :class:`LLMResponse` / ``str`` values
    (consumed in order) or a callable ``fn(messages, tools) -> LLMResponse``.
    """

    def __init__(
        self,
        responses: t.Sequence[LLMResponse | str] | None = None,
        *,
        handler: t.Callable[[list[Message], list[dict[str, t.Any]]], LLMResponse | str]
        | None = None,
        model: str = "mock-model",
    ) -> None:
        self._responses = list(responses or [])
        self._handler = handler
        self.model = model
        self.calls: list[dict[str, t.Any]] = []
        self._cursor = 0

    def _coerce_response(self, item: LLMResponse | str) -> LLMResponse:
        if isinstance(item, LLMResponse):
            return item
        return LLMResponse(
            content=str(item),
            model=self.model,
            usage=Usage(input_tokens=10, output_tokens=max(1, len(str(item).split()))),
        )

    def complete(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> LLMResponse:
        msg_list = list(messages)
        tool_list = list(tools)
        self.calls.append(
            {
                "messages": msg_list,
                "tools": tool_list,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": response_format,
            }
        )
        if self._handler is not None:
            return self._coerce_response(self._handler(msg_list, tool_list))
        if self._cursor >= len(self._responses):
            raise LLMProviderError(
                f"MockLLMProvider exhausted after {self._cursor} scripted response(s)."
            )
        item = self._responses[self._cursor]
        self._cursor += 1
        return self._coerce_response(item)

    async def acomplete(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> LLMResponse:
        return self.complete(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )

    def stream(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> t.Iterator[LLMChunk]:
        resp = self.complete(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        words = resp.content.split(" ") if resp.content else []
        for idx, word in enumerate(words):
            suffix = " " if idx < len(words) - 1 else ""
            yield LLMChunk(delta=word + suffix)
        yield LLMChunk(
            tool_calls=list(resp.tool_calls),
            finish_reason=resp.finish_reason,
            usage=resp.usage,
        )

    async def astream(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> t.AsyncIterator[LLMChunk]:
        for chunk in self.stream(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        ):
            yield chunk


def _parse_retry_after(value: str | None) -> float | None:
    """Parse an HTTP ``Retry-After`` header (delta seconds or HTTP date)."""
    if not value:
        return None
    raw = value.strip()
    try:
        seconds = float(raw)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def _read_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        return exc.read().decode("utf-8", errors="replace")[:500]
    except Exception:
        return ""


class OpenAICompatibleProvider:
    """Zero-dependency HTTP client for OpenAI-compatible chat completion APIs.

    Works with OpenAI, Ollama, vLLM, LiteLLM, Groq, Together, and any server
    implementing ``POST /chat/completions``.
    """

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        headers: t.Mapping[str, str] | None = None,
        require_api_key: bool = True,
    ) -> None:
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.extra_headers = dict(headers or {})
        if require_api_key and not self.api_key and "api.openai.com" in self.base_url:
            raise ConfigurationError(
                "OpenAICompatibleProvider requires an API key for api.openai.com. "
                "Pass api_key=... or set the OPENAI_API_KEY environment variable."
            )

    def _build_request(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]],
        temperature: float | None,
        max_tokens: int | None,
        response_format: dict[str, t.Any] | None,
        stream: bool,
    ) -> urllib.request.Request:
        if not self.base_url.startswith(("http://", "https://")):
            raise ConfigurationError(
                f"Invalid base_url {self.base_url!r}: scheme must be http or https."
            )
        payload: dict[str, t.Any] = {
            "model": self.model,
            "messages": [m.to_openai_dict() for m in messages],
            "stream": stream,
        }
        if tools:
            payload["tools"] = list(tools)
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if response_format is not None:
            payload["response_format"] = response_format

        req_headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
            **self.extra_headers,
        }
        if self.api_key:
            req_headers["Authorization"] = f"Bearer {self.api_key}"

        return urllib.request.Request(  # noqa: S310
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=req_headers,
            method="POST",
        )

    @staticmethod
    def _http_error(exc: urllib.error.HTTPError, *, streaming: bool) -> LLMProviderError:
        body = _read_error_body(exc)
        label = "LLM streaming API" if streaming else "LLM API"
        if exc.code == 429 or exc.code >= 500:
            retry_after = _parse_retry_after(
                exc.headers.get("Retry-After") if exc.headers is not None else None
            )
            return RetryableLLMProviderError(
                f"{label} returned {exc.code}: {body}", retry_after=retry_after
            )
        return LLMProviderError(f"{label} returned {exc.code}: {body}")

    def complete(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> LLMResponse:
        req = self._build_request(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            stream=False,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc, streaming=False) from exc
        except http.client.IncompleteRead as exc:
            raise RetryableLLMProviderError(
                "LLM API response was interrupted before completion"
            ) from exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            raise RetryableLLMProviderError(
                f"LLM API request failed: {type(exc).__name__}"
            ) from exc

        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMProviderError("LLM API returned invalid JSON") from exc

        return _parse_openai_response(data, default_model=self.model)

    async def acomplete(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> LLMResponse:
        return await run_in_threadpool(
            self.complete,
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )

    def stream(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> t.Iterator[LLMChunk]:
        req = self._build_request(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            stream=True,
        )
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)  # noqa: S310
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc, streaming=True) from exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            raise RetryableLLMProviderError(
                f"LLM streaming API request failed: {type(exc).__name__}"
            ) from exc

        pending_calls: dict[int, dict[str, t.Any]] = {}
        with resp:
            try:
                for event in parse_sse_lines(resp):
                    if not event.data:
                        continue
                    if event.data.strip() == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(event.data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk_data.get("choices") or []
                    usage_raw = chunk_data.get("usage")
                    usage = (
                        Usage(
                            input_tokens=int(usage_raw.get("prompt_tokens", 0)),
                            output_tokens=int(usage_raw.get("completion_tokens", 0)),
                        )
                        if isinstance(usage_raw, dict)
                        else None
                    )
                    if not choices:
                        if usage is not None:
                            yield LLMChunk(usage=usage)
                        continue
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or ""
                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        entry = pending_calls.setdefault(
                            idx, {"id": "", "name": "", "arguments": ""}
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["arguments"] += fn["arguments"]
                    finish_reason = choice.get("finish_reason")
                    if content or finish_reason or usage:
                        emitted_calls: list[ToolCall] = []
                        if finish_reason and pending_calls:
                            for _, entry in sorted(pending_calls.items()):
                                emitted_calls.append(
                                    ToolCall(
                                        id=entry["id"] or f"call_{len(emitted_calls)}",
                                        name=entry["name"],
                                        arguments=_safe_parse_json_dict(entry["arguments"]),
                                    )
                                )
                            pending_calls.clear()
                        yield LLMChunk(
                            delta=content,
                            tool_calls=emitted_calls,
                            finish_reason=finish_reason,
                            usage=usage,
                        )
            except http.client.IncompleteRead as exc:
                raise RetryableLLMProviderError(
                    "LLM streaming API response was interrupted before completion"
                ) from exc
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
            ) as exc:
                raise RetryableLLMProviderError(
                    f"LLM streaming API request failed: {type(exc).__name__}"
                ) from exc

    async def astream(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> t.AsyncIterator[LLMChunk]:
        from ..concurrency import iterate_in_threadpool

        async for chunk in iterate_in_threadpool(
            self.stream(
                messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )
        ):
            yield chunk


class RetryableLLMProviderError(LLMProviderError):
    """Raised when a provider failure is retryable."""

    def __init__(self, message: str = "", *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class _RetryCancelled(LLMProviderError):
    """Internal signal that stops a retry loop after caller cancellation."""


class RetryLLMProvider:
    """Wrapper that adds retry, exponential backoff, and fallback chain to an LLMProvider.

    Usage::

        primary = OpenAICompatibleProvider(...)
        fallback = MockLLMProvider(responses=["fallback"])
        provider = RetryLLMProvider(
            primary,
            fallbacks=[fallback],
            max_attempts=3,
            base_delay=0.1,
            max_delay=2.0,
        )
    """

    def __init__(
        self,
        provider: LLMProvider,
        *,
        fallbacks: t.Sequence[LLMProvider] = (),
        max_attempts: int = 3,
        base_delay: float = 0.5,
        max_delay: float = 30.0,
        jitter: bool = True,
        retryable: t.Callable[[Exception], bool] | None = None,
    ) -> None:
        if not math.isfinite(base_delay) or not math.isfinite(max_delay):
            raise ConfigurationError(
                "RetryLLMProvider base_delay and max_delay must be finite numbers"
            )
        self._primary = provider
        self._fallbacks = list(fallbacks)
        self._max_attempts = max(1, max_attempts)
        self._base_delay = max(0.0, base_delay)
        self._max_delay = max(0.0, max_delay)
        self._jitter = jitter
        self._retryable = retryable or (
            lambda exc: isinstance(
                exc, (RetryableLLMProviderError, TimeoutError, OSError, http.client.IncompleteRead)
            )
        )
        self._logger = logging.getLogger("slowfw.ai")

    def _retry_delay(self, attempt: int, retry_after: float | None = None) -> float:
        cap = self._max_delay
        if retry_after is not None and math.isfinite(retry_after):
            return max(0.0, min(max(0.0, retry_after), cap))
        if self._base_delay <= 0.0 or cap <= 0.0:
            delay = 0.0
        elif self._base_delay >= cap:
            delay = cap
        else:
            steps = max(0, attempt - 1)
            # Find the exponent that reaches the cap using logarithms so the
            # geometric series never overflows for large attempt numbers.
            threshold = max(0, math.ceil(math.log2(cap) - math.log2(self._base_delay)))
            exponent = min(steps, threshold)
            try:
                delay = min(math.ldexp(self._base_delay, exponent), cap)
            except OverflowError:
                delay = cap
        if self._jitter:
            delay *= 0.5 + random.random() * 0.5  # noqa: S311
        return max(0.0, delay)

    @staticmethod
    def _retry_after_for(exc: Exception) -> float | None:
        if isinstance(exc, RetryableLLMProviderError):
            return exc.retry_after
        value = getattr(exc, "retry_after", None)
        return float(value) if isinstance(value, int | float) else None

    @staticmethod
    def _raise_if_cancelled(cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise _RetryCancelled("Retry cancelled")

    @staticmethod
    def _wait(delay: float, cancel_event: threading.Event | None) -> bool:
        if cancel_event is None:
            time.sleep(delay)
            return True
        return not cancel_event.wait(delay)

    def _try_complete(
        self,
        provider: LLMProvider,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]],
        temperature: float | None,
        max_tokens: int | None,
        response_format: dict[str, t.Any] | None,
        cancel_event: threading.Event | None = None,
    ) -> LLMResponse:
        last_exc: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            self._raise_if_cancelled(cancel_event)
            try:
                return provider.complete(
                    messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                )
            except _RetryCancelled:
                raise
            except Exception as exc:
                if cancel_event is not None and cancel_event.is_set():
                    raise _RetryCancelled("Retry cancelled") from exc
                last_exc = exc
                if not self._retryable(exc) or attempt == self._max_attempts:
                    raise
                delay = self._retry_delay(attempt, self._retry_after_for(exc))
                self._logger.warning(
                    "LLM provider %s failed on attempt %d/%d (%s); retrying in %.3fs",
                    type(provider).__name__,
                    attempt,
                    self._max_attempts,
                    type(exc).__name__,
                    delay,
                )
                if not self._wait(delay, cancel_event):
                    raise _RetryCancelled("Retry cancelled") from exc
        assert last_exc is not None
        raise last_exc

    def _complete(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]],
        temperature: float | None,
        max_tokens: int | None,
        response_format: dict[str, t.Any] | None,
        cancel_event: threading.Event | None,
    ) -> LLMResponse:
        providers = [self._primary, *self._fallbacks]
        last_exc: Exception | None = None
        for index, prov in enumerate(providers):
            self._raise_if_cancelled(cancel_event)
            try:
                response = self._try_complete(
                    prov,
                    messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                    cancel_event=cancel_event,
                )
            except _RetryCancelled:
                raise
            except Exception as exc:
                if cancel_event is not None and cancel_event.is_set():
                    raise _RetryCancelled("Retry cancelled") from exc
                last_exc = exc
                if index + 1 < len(providers):
                    self._logger.warning(
                        "LLM provider %s failed (%s); falling back to %s",
                        type(prov).__name__,
                        type(exc).__name__,
                        type(providers[index + 1]).__name__,
                    )
                continue
            if index > 0:
                self._logger.warning(
                    "LLM fallback %s succeeded after %d provider failure(s)",
                    type(prov).__name__,
                    index,
                )
            return response
        assert last_exc is not None
        raise last_exc

    def complete(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> LLMResponse:
        return self._complete(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            cancel_event=None,
        )

    async def acomplete(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> LLMResponse:
        cancel_event = threading.Event()
        try:
            return await run_in_threadpool(
                self._complete,
                messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                cancel_event=cancel_event,
            )
        finally:
            cancel_event.set()

    def _chunk_response(self, resp: LLMResponse) -> t.Iterator[LLMChunk]:
        words = resp.content.split(" ") if resp.content else []
        for idx, word in enumerate(words):
            suffix = " " if idx < len(words) - 1 else ""
            yield LLMChunk(delta=word + suffix)
        yield LLMChunk(
            tool_calls=list(resp.tool_calls),
            finish_reason=resp.finish_reason,
            usage=resp.usage,
        )

    def _stream(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]],
        temperature: float | None,
        max_tokens: int | None,
        response_format: dict[str, t.Any] | None,
        cancel_event: threading.Event | None,
    ) -> t.Iterator[LLMChunk]:
        providers = [self._primary, *self._fallbacks]
        last_exc: Exception | None = None
        for index, prov in enumerate(providers):
            self._raise_if_cancelled(cancel_event)
            stream_fn = getattr(prov, "stream", None)
            if stream_fn is None:
                try:
                    resp = self._try_complete(
                        prov,
                        messages,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format=response_format,
                        cancel_event=cancel_event,
                    )
                except _RetryCancelled:
                    raise
                except Exception as exc:
                    if cancel_event is not None and cancel_event.is_set():
                        raise _RetryCancelled("Retry cancelled") from exc
                    last_exc = exc
                    if index + 1 < len(providers):
                        self._logger.warning(
                            "LLM provider %s stream failed (%s); falling back to %s",
                            type(prov).__name__,
                            type(exc).__name__,
                            type(providers[index + 1]).__name__,
                        )
                    continue
                yield from self._chunk_response(resp)
                return

            for attempt in range(1, self._max_attempts + 1):
                self._raise_if_cancelled(cancel_event)
                emitted = False
                iterator: t.Iterator[LLMChunk] | None = None
                try:
                    iterator = iter(
                        stream_fn(
                            messages,
                            tools=tools,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            response_format=response_format,
                        )
                    )
                    while True:
                        try:
                            chunk = next(iterator)
                        except StopIteration:
                            return
                        emitted = True
                        yield chunk
                except _RetryCancelled:
                    raise
                except Exception as exc:
                    if emitted:
                        # Output has already been exposed; never append output
                        # from another attempt or fallback provider.
                        raise
                    if cancel_event is not None and cancel_event.is_set():
                        raise _RetryCancelled("Retry cancelled") from exc
                    last_exc = exc
                    if not self._retryable(exc) or attempt == self._max_attempts:
                        break
                    delay = self._retry_delay(attempt, self._retry_after_for(exc))
                    self._logger.warning(
                        "LLM provider %s stream failed on attempt %d/%d (%s); retrying in %.3fs",
                        type(prov).__name__,
                        attempt,
                        self._max_attempts,
                        type(exc).__name__,
                        delay,
                    )
                    if not self._wait(delay, cancel_event):
                        raise _RetryCancelled("Retry cancelled") from exc
                finally:
                    if iterator is not None:
                        close = getattr(iterator, "close", None)
                        if close is not None:
                            try:
                                close()
                            except Exception as close_exc:
                                self._logger.debug(
                                    "Failed to close LLM stream (%s)",
                                    type(close_exc).__name__,
                                )
            if index + 1 < len(providers):
                self._logger.warning(
                    "LLM provider %s stream failed (%s); falling back to %s",
                    type(prov).__name__,
                    type(last_exc).__name__ if last_exc is not None else "unknown",
                    type(providers[index + 1]).__name__,
                )
        assert last_exc is not None
        raise last_exc

    def stream(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> t.Iterator[LLMChunk]:
        yield from self._stream(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            cancel_event=None,
        )

    async def astream(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> t.AsyncIterator[LLMChunk]:
        cancel_event = threading.Event()
        iterator = self._stream(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            cancel_event=cancel_event,
        )
        sentinel: t.Any = object()
        try:
            while True:
                chunk = await run_in_threadpool(next, iterator, sentinel)
                if chunk is sentinel:
                    break
                yield chunk
        finally:
            cancel_event.set()
            close = getattr(iterator, "close", None)
            if close is not None:
                try:
                    close()
                except (ValueError, RuntimeError) as exc:
                    self._logger.debug(
                        "LLM stream could not be closed synchronously (%s)",
                        type(exc).__name__,
                    )


def _safe_parse_json_dict(raw: str | dict[str, t.Any]) -> dict[str, t.Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {}


def _parse_openai_response(data: dict[str, t.Any], *, default_model: str) -> LLMResponse:
    choices = data.get("choices") or []
    if not choices:
        raise LLMProviderError("LLM API returned no choices")
    choice = choices[0]
    message = choice.get("message") or {}
    raw_calls = message.get("tool_calls") or []
    tool_calls = [
        ToolCall(
            id=str(tc.get("id", f"call_{i}")),
            name=str((tc.get("function") or {}).get("name", "")),
            arguments=_safe_parse_json_dict((tc.get("function") or {}).get("arguments", "")),
        )
        for i, tc in enumerate(raw_calls)
    ]
    usage_raw = data.get("usage") or {}
    usage = Usage(
        input_tokens=int(usage_raw.get("prompt_tokens", 0)),
        output_tokens=int(usage_raw.get("completion_tokens", 0)),
    )
    return LLMResponse(
        content=str(message.get("content") or ""),
        tool_calls=tool_calls,
        finish_reason=str(choice.get("finish_reason") or "stop"),
        usage=usage,
        model=str(data.get("model") or default_model),
        raw=data,
    )
