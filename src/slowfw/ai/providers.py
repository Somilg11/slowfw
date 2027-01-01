"""Protocol-neutral LLM provider abstraction with zero runtime dependencies.

Defines clean message/tool/response types plus:

* :class:`MockLLMProvider` -- deterministic scripted provider for tests & evals.
* :class:`GeminiProvider` -- stdlib ``urllib`` client for the Google Gemini API.
* :class:`OpenAICompatibleProvider` -- stdlib ``urllib`` client supporting
  OpenAI, Azure OpenAI, vLLM, Ollama, Groq, LiteLLM, and any compatible API,
  including streaming SSE token deltas.
* :class:`TokenBudget` -- hard ceilings on token usage and step counts.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import typing as t
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field

from ..concurrency import run_in_threadpool
from ..exceptions import ConfigurationError, SlowAPIError
from ..sse import parse_sse_lines

__all__ = [
    "GeminiProvider",
    "LLMChunk",
    "LLMProvider",
    "LLMProviderError",
    "LLMResponse",
    "Message",
    "MockLLMProvider",
    "OpenAICompatibleProvider",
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
    #: Provider-specific extras (for example Gemini thought signatures).
    metadata: dict[str, t.Any] = field(default_factory=dict)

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
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise LLMProviderError(f"LLM API returned {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMProviderError(f"LLM API request failed: {exc}") from exc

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
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise LLMProviderError(f"LLM streaming API returned {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMProviderError(f"LLM streaming API request failed: {exc}") from exc

        pending_calls: dict[int, dict[str, t.Any]] = {}
        with resp:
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
                    entry = pending_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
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


# ---------------------------------------------------------------------------
# Google Gemini native provider
# ---------------------------------------------------------------------------


# Keys Gemini's Schema object does not accept from JSON Schema output.
_GEMINI_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "additionalProperties",
        "$schema",
        "$id",
        "$defs",
        "definitions",
        "default",
        "examples",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "title",
    }
)


def _gemini_schema(
    schema: t.Any,
    defs: dict[str, t.Any] | None = None,
    _seen_refs: frozenset[str] = frozenset(),
) -> t.Any:
    """Convert a JSON Schema fragment into a Gemini-compatible schema.

    Resolves local ``$ref`` pointers, inlines ``$defs``/``definitions``,
    uppercases primitive type names, preserves nullability, breaks recursive
    reference cycles, and drops keywords Gemini rejects.
    """
    if not isinstance(schema, dict):
        return schema
    if defs is None:
        defs = {}
        for container in ("$defs", "definitions"):
            if isinstance(schema.get(container), dict):
                defs.update(schema[container])
    ref = schema.get("$ref")
    if isinstance(ref, str):
        name = ref.rsplit("/", 1)[-1]
        target = defs.get(name)
        if isinstance(target, dict) and name not in _seen_refs:
            resolved = _gemini_schema(target, defs, _seen_refs | {name})
        else:
            # Unknown or recursive reference: stop without recursing forever.
            resolved = {}
        siblings = {
            key: value
            for key, value in schema.items()
            if key != "$ref" and key not in _GEMINI_UNSUPPORTED_SCHEMA_KEYS
        }
        if siblings:
            resolved = {**resolved, **_gemini_schema(siblings, defs, _seen_refs)}
        return resolved
    out: dict[str, t.Any] = {}
    for key, value in schema.items():
        if key in _GEMINI_UNSUPPORTED_SCHEMA_KEYS:
            continue
        if key == "type" and isinstance(value, str):
            out[key] = value.upper()
        elif key == "type" and isinstance(value, list):
            non_null = [v for v in value if v != "null"]
            if "null" in value:
                out["nullable"] = True
            if len(non_null) == 1 and isinstance(non_null[0], str):
                out["type"] = non_null[0].upper()
            elif non_null:
                out["anyOf"] = [{"type": v.upper()} if isinstance(v, str) else v for v in non_null]
        elif key in ("anyOf", "oneOf"):
            variants = (
                [_gemini_schema(v, defs, _seen_refs) for v in value]
                if isinstance(value, list)
                else []
            )
            has_null = any(isinstance(v, dict) and v.get("type") == "NULL" for v in variants)
            non_null = [
                v for v in variants if not (isinstance(v, dict) and v.get("type") == "NULL")
            ]
            if has_null:
                out["nullable"] = True
            if len(non_null) == 1:
                out.update(non_null[0])
                if has_null:
                    out["nullable"] = True
            elif non_null:
                out["anyOf"] = non_null
            else:
                out["nullable"] = True
        elif key == "properties" and isinstance(value, dict):
            out[key] = {name: _gemini_schema(sub, defs, _seen_refs) for name, sub in value.items()}
        elif key == "items":
            out[key] = _gemini_schema(value, defs, _seen_refs)
        elif key == "allOf" and isinstance(value, list):
            merged: dict[str, t.Any] = {"type": "OBJECT", "properties": {}}
            for sub in value:
                conv = _gemini_schema(sub, defs, _seen_refs)
                if conv.get("type"):
                    merged["type"] = conv["type"]
                merged.setdefault("properties", {}).update(conv.get("properties") or {})
                if conv.get("required"):
                    merged.setdefault("required", []).extend(conv["required"])
                for extra_key in ("description", "nullable", "enum", "items"):
                    if extra_key in conv:
                        merged[extra_key] = conv[extra_key]
            out.update(merged)
        else:
            out[key] = value
    return out


def _gemini_usage(usage_raw: t.Any) -> Usage:
    """Convert Gemini ``usageMetadata`` into :class:`Usage`.

    Gemini reports thinking tokens and tool-use prompt tokens separately;
    they count toward the billable totals, so fold them in.
    """
    if not isinstance(usage_raw, dict):
        return Usage()

    def _as_int(key: str) -> int:
        try:
            return int(usage_raw.get(key, 0) or 0)
        except (TypeError, ValueError):
            return 0

    input_tokens = _as_int("promptTokenCount") + _as_int("toolUsePromptTokenCount")
    output_tokens = _as_int("candidatesTokenCount") + _as_int("thoughtsTokenCount")
    return Usage(input_tokens=input_tokens, output_tokens=output_tokens)


class GeminiProvider:
    """Zero-dependency HTTP client for the Google Gemini ``generateContent`` API.

    Supports completion and streaming, function/tool calls, structured
    responses (``response_format``) and usage reporting.  All HTTP traffic
    goes through the stdlib ``urllib`` module so no runtime dependency is
    added.
    """

    def __init__(
        self,
        *,
        model: str = "gemini-2.0-flash",
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 60.0,
        headers: t.Mapping[str, str] | None = None,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", model):
            raise ConfigurationError(f"Invalid Gemini model name {model!r}.")
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
        self.base_url = base_url.rstrip("/")
        parsed_url = urllib.parse.urlsplit(self.base_url)
        loopback = parsed_url.hostname in {"localhost", "127.0.0.1", "::1"}
        if parsed_url.scheme.lower() != "https" and not (parsed_url.scheme == "http" and loopback):
            raise ConfigurationError(
                "GeminiProvider requires an https:// base_url so the API key is never "
                "sent over plain HTTP."
            )
        self.timeout = timeout
        self.extra_headers = dict(headers or {})
        if not self.api_key:
            raise ConfigurationError(
                "GeminiProvider requires an API key. Pass api_key=... or set "
                "the GEMINI_API_KEY environment variable."
            )

    # ------------------------------------------------------------------ helpers

    def _redact(self, text: str) -> str:
        """Remove the API key from error text before it reaches callers or logs."""
        if self.api_key:
            text = text.replace(self.api_key, "[REDACTED]")
        return text

    def _gemini_contents(
        self, messages: t.Sequence[Message]
    ) -> tuple[list[dict[str, t.Any]], str | None]:
        """Convert provider-neutral messages to Gemini ``contents`` list.

        Returns ``(contents, system_instruction_text)``.
        """
        contents: list[dict[str, t.Any]] = []
        system_parts: list[str] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append(msg.content)
                continue

            if msg.role == "assistant":
                parts: list[dict[str, t.Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    fc_part: dict[str, t.Any] = {
                        "functionCall": {
                            "name": tc.name,
                            "args": tc.arguments,
                        }
                    }
                    if tc.metadata.get("gemini_id_present"):
                        fc_part["functionCall"]["id"] = tc.id
                    signature = tc.metadata.get("gemini_thought_signature")
                    if signature:
                        fc_part["thoughtSignature"] = signature
                    parts.append(fc_part)
                if not parts:
                    parts.append({"text": ""})
                contents.append({"role": "model", "parts": parts})
                continue

            if msg.role == "tool":
                # Function result → functionResponse part. Collect consecutive
                # tool results into a single user turn (parallel calls).
                response_payload = {"result": msg.content}
                try:
                    parsed = json.loads(msg.content)
                    if isinstance(parsed, dict):
                        response_payload = parsed
                except (json.JSONDecodeError, TypeError):
                    pass
                fr: dict[str, t.Any] = {
                    "name": msg.name or "",
                    "response": response_payload,
                }
                if msg.tool_call_id:
                    fr["id"] = msg.tool_call_id
                # Append to an existing trailing user turn if it only holds
                # functionResponse parts (parallel tool results).
                if (
                    contents
                    and contents[-1].get("role") == "user"
                    and contents[-1].get("parts")
                    and all(
                        isinstance(pp, dict) and "functionResponse" in pp
                        for pp in contents[-1]["parts"]
                    )
                ):
                    contents[-1]["parts"].append({"functionResponse": fr})
                else:
                    contents.append(
                        {
                            "role": "user",
                            "parts": [{"functionResponse": fr}],
                        }
                    )
                continue

            # user (default)
            parts = []
            if msg.content:
                parts.append({"text": msg.content})
            if not parts:
                parts.append({"text": ""})
            contents.append({"role": "user", "parts": parts})

        system_instruction = "\n".join(system_parts) if system_parts else None
        return contents, system_instruction

    def _gemini_tools(self, tools: t.Sequence[dict[str, t.Any]]) -> list[dict[str, t.Any]] | None:
        """Convert OpenAI-style tool schemas to Gemini ``tools``."""
        declarations: list[dict[str, t.Any]] = []
        for tool in tools:
            # Already in Gemini format?
            if "functionDeclarations" in tool:
                declarations.extend(tool["functionDeclarations"])
                continue
            # OpenAI format: {"type": "function", "function": {...}}
            fn = tool.get("function") if isinstance(tool, dict) else None
            if fn is None and isinstance(tool, dict) and "name" in tool:
                fn = tool
            if not isinstance(fn, dict):
                continue
            decl: dict[str, t.Any] = {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
            }
            params = fn.get("parameters")
            if params:
                decl["parameters"] = _gemini_schema(params)
            declarations.append(decl)
        if not declarations:
            return None
        return [{"functionDeclarations": declarations}]

    def _build_request_body(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]],
        temperature: float | None,
        max_tokens: int | None,
        response_format: dict[str, t.Any] | None,
        stream: bool,
    ) -> dict[str, t.Any]:
        contents, system_instruction = self._gemini_contents(messages)
        payload: dict[str, t.Any] = {"contents": contents}
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        gemini_tools = self._gemini_tools(tools)
        if gemini_tools:
            payload["tools"] = gemini_tools

        gen_config: dict[str, t.Any] = {}
        if temperature is not None:
            gen_config["temperature"] = temperature
        if max_tokens is not None:
            gen_config["maxOutputTokens"] = max_tokens
        if response_format is not None:
            # Map OpenAI response_format to Gemini responseMimeType
            rf_type = response_format.get("type") if isinstance(response_format, dict) else None
            if rf_type in ("json_object", "json_schema"):
                gen_config["responseMimeType"] = "application/json"
            schema = (
                response_format.get("json_schema") if isinstance(response_format, dict) else None
            )
            if isinstance(schema, dict):
                js = schema.get("schema")
                if isinstance(js, dict):
                    gen_config["responseSchema"] = _gemini_schema(js)
        if gen_config:
            payload["generationConfig"] = gen_config

        return payload

    def _endpoint(self, stream: bool) -> str:
        method = "streamGenerateContent" if stream else "generateContent"
        return f"{self.base_url}/models/{self.model}:{method}"

    def _request_url(self, stream: bool) -> str:
        url = self._endpoint(stream)
        if stream:
            url += "?alt=sse"
        return url

    def _parse_response(self, data: t.Any) -> LLMResponse:
        if not isinstance(data, dict):
            raise LLMProviderError("Gemini API returned a malformed response")
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMProviderError("Gemini API returned no candidates")
        candidate = candidates[0]
        content_obj = candidate.get("content") or {}
        parts = content_obj.get("parts") or []

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for part in parts:
            if "text" in part:
                text_parts.append(str(part["text"]))
            elif "functionCall" in part:
                fc = part["functionCall"] or {}
                metadata: dict[str, t.Any] = {}
                if fc.get("id"):
                    metadata["gemini_id_present"] = True
                signature = part.get("thoughtSignature")
                if isinstance(signature, str) and signature:
                    metadata["gemini_thought_signature"] = signature
                call_id = str(fc.get("id") or "")
                if not call_id:
                    # Upstream omits IDs on some models; generate a unique
                    # synthetic ID so tool results can be correlated locally.
                    call_id = f"gemini_call_{uuid.uuid4().hex}"
                tool_calls.append(
                    ToolCall(
                        id=call_id,
                        name=str(fc.get("name", "")),
                        arguments=_safe_parse_json_dict(fc.get("args", {})),
                        metadata=metadata,
                    )
                )

        finish_reason_raw = candidate.get("finishReason") or "STOP"
        finish_reason = finish_reason_raw.lower()
        if finish_reason == "stop":
            finish_reason = "stop"
        elif finish_reason in ("max_tokens", "max_output_tokens"):
            finish_reason = "length"

        usage = _gemini_usage(data.get("usageMetadata"))

        return LLMResponse(
            content="".join(text_parts),
            tool_calls=tool_calls,
            finish_reason=finish_reason or "stop",
            usage=usage,
            model=str(data.get("modelVersion") or self.model),
            raw=data,
        )

    # ------------------------------------------------------------------ sync

    def complete(
        self,
        messages: t.Sequence[Message],
        *,
        tools: t.Sequence[dict[str, t.Any]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, t.Any] | None = None,
    ) -> LLMResponse:
        body = self._build_request_body(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            stream=False,
        )
        req = urllib.request.Request(  # noqa: S310
            self._request_url(False),
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                **self.extra_headers,
            },
            method="POST",
        )
        # Unredirected: urllib drops this header when a redirect crosses to
        # another origin, so the API key never leaks to a third-party host.
        req.add_unredirected_header("x-goog-api-key", t.cast(str, self.api_key))
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                err_body = ""
            raise LLMProviderError(
                self._redact(f"Gemini API returned {exc.code}: {err_body}")
            ) from exc
        except json.JSONDecodeError as exc:
            raise LLMProviderError(
                self._redact(f"Gemini API returned invalid JSON: {exc}")
            ) from exc
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
        ) as exc:
            raise LLMProviderError(self._redact(f"Gemini API request failed: {exc}")) from exc

        return self._parse_response(data)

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
        body = self._build_request_body(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            stream=True,
        )
        url = self._request_url(True)
        req = urllib.request.Request(  # noqa: S310
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                **self.extra_headers,
            },
            method="POST",
        )
        req.add_unredirected_header("x-goog-api-key", t.cast(str, self.api_key))
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)  # noqa: S310
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                err_body = ""
            raise LLMProviderError(
                self._redact(f"Gemini streaming API returned {exc.code}: {err_body}")
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            raise LLMProviderError(
                self._redact(f"Gemini streaming API request failed: {exc}")
            ) from exc

        pending_calls: list[dict[str, t.Any]] = []
        saw_finish = False
        latest_usage = None
        try:
            with resp:
                # Gemini streams newline-delimited JSON (not SSE).  Read line by line.
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    # Strip SSE-style "data: " prefix if present.
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    if not line or line == "[DONE]":
                        continue
                    try:
                        chunk_data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(chunk_data, dict):
                        continue
                    candidates = chunk_data.get("candidates") or []
                    if not candidates:
                        prompt_feedback = chunk_data.get("promptFeedback")
                        if isinstance(prompt_feedback, dict) and prompt_feedback.get("blockReason"):
                            raise LLMProviderError(
                                f"Gemini prompt blocked: {prompt_feedback.get('blockReason')}"
                            )
                        usage_raw = chunk_data.get("usageMetadata")
                        if isinstance(usage_raw, dict):
                            latest_usage = _gemini_usage(usage_raw)
                        continue
                    candidate = candidates[0]
                    content_obj = candidate.get("content") or {}
                    parts = content_obj.get("parts") or []
                    delta_text = ""
                    for part in parts:
                        if "text" in part:
                            delta_text += str(part["text"])
                        elif "functionCall" in part:
                            fc = part["functionCall"] or {}
                            call_metadata: dict[str, t.Any] = {}
                            if fc.get("id"):
                                call_metadata["gemini_id_present"] = True
                            signature = part.get("thoughtSignature")
                            if isinstance(signature, str) and signature:
                                call_metadata["gemini_thought_signature"] = signature
                            call_id = str(fc.get("id") or "")
                            if not call_id:
                                call_id = f"gemini_call_{uuid.uuid4().hex}"
                            pending_calls.append(
                                {
                                    "id": call_id,
                                    "name": str(fc.get("name", "")),
                                    "arguments": _safe_parse_json_dict(fc.get("args", {})),
                                    "metadata": call_metadata,
                                }
                            )
                    finish_reason_raw = candidate.get("finishReason")
                    finish_reason = None
                    if finish_reason_raw:
                        saw_finish = True
                        fr = str(finish_reason_raw).lower()
                        finish_reason = (
                            "length" if fr in ("max_tokens", "max_output_tokens") else fr
                        )

                    usage_raw = chunk_data.get("usageMetadata")
                    if isinstance(usage_raw, dict):
                        latest_usage = _gemini_usage(usage_raw)

                    emitted_calls: list[ToolCall] = []
                    if finish_reason and pending_calls:
                        for entry in pending_calls:
                            emitted_calls.append(
                                ToolCall(
                                    id=entry["id"],
                                    name=entry["name"],
                                    arguments=entry["arguments"],
                                    metadata=entry.get("metadata") or {},
                                )
                            )
                        pending_calls.clear()

                    if delta_text or emitted_calls or finish_reason:
                        yield LLMChunk(
                            delta=delta_text,
                            tool_calls=emitted_calls,
                            finish_reason=finish_reason,
                        )

        except (TimeoutError, OSError, http.client.HTTPException) as exc:
            raise LLMProviderError(self._redact(f"Gemini streaming read failed: {exc}")) from exc
        finally:
            try:
                resp.close()
            except Exception:  # noqa: S110
                pass

        if latest_usage is not None:
            yield LLMChunk(usage=latest_usage)

        if not saw_finish:
            # No upstream finish reason arrived: surface missing completion
            # (finish_reason=None) so callers can withhold success.
            yield LLMChunk(finish_reason=None)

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
