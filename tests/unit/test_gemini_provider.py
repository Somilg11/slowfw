"""Targeted regression tests for GeminiProvider."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import pytest

from slowfw.ai import GeminiProvider, LLMProviderError, Message, ToolCall
from slowfw.ai.providers import _gemini_schema
from slowfw.exceptions import ConfigurationError

API_KEY = "test-secret-key-123"


class FakeResponse:
    def __init__(self, payload: bytes | object):
        if not isinstance(payload, bytes):
            payload = json.dumps(payload).encode("utf-8")
        self._payload = payload
        self.closed = False

    def read(self) -> bytes:
        return self._payload

    def __iter__(self):
        return iter(self._payload.splitlines(keepends=True))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        self.closed = True


def _ok_payload() -> dict:
    return {
        "candidates": [
            {
                "content": {"parts": [{"text": "hello"}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1},
        "modelVersion": "gemini-2.0-flash",
    }


def _provider(**kwargs) -> GeminiProvider:
    return GeminiProvider(api_key=API_KEY, **kwargs)


def test_https_enforced_for_remote_base_url():
    with pytest.raises(ConfigurationError):
        _provider(base_url="http://example.com/v1beta")
    # Loopback HTTP stays available for local proxies and tests.
    assert _provider(base_url="http://localhost:8080/v1beta").base_url.startswith("http://")
    assert _provider(base_url="https://example.com/v1beta").base_url.startswith("https://")


def test_api_key_sent_in_unredirected_header_not_url(monkeypatch):
    captured: dict = {}

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        captured["timeout"] = timeout
        return FakeResponse(_ok_payload())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    resp = _provider().complete([Message(role="user", content="hi")])
    req = captured["req"]
    assert resp.content == "hello"
    assert API_KEY not in req.full_url
    assert req.unredirected_hdrs.get("X-goog-api-key") == API_KEY
    assert API_KEY not in json.dumps(req.headers)


def test_http_error_body_redacts_api_key(monkeypatch):
    def fake_urlopen(req, timeout=None):
        body = io.BytesIO(f"bad key {API_KEY} not valid".encode())
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, body)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(LLMProviderError) as exc_info:
        _provider().complete([Message(role="user", content="hi")])
    message = str(exc_info.value)
    assert API_KEY not in message
    assert "[REDACTED]" in message


def test_stream_http_error_redacts_api_key(monkeypatch):
    def fake_urlopen(req, timeout=None):
        body = io.BytesIO(f"rejected {API_KEY}".encode())
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, body)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(LLMProviderError) as exc_info:
        list(_provider().stream([Message(role="user", content="hi")]))
    assert API_KEY not in str(exc_info.value)


def test_malformed_responses_raise_provider_error(monkeypatch):
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda req, timeout=None: FakeResponse({"candidates": []})
    )
    with pytest.raises(LLMProviderError):
        _provider().complete([Message(role="user", content="hi")])

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResponse([1, 2]))
    with pytest.raises(LLMProviderError):
        _provider().complete([Message(role="user", content="hi")])

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda req, timeout=None: FakeResponse(b"not json")
    )
    with pytest.raises(LLMProviderError):
        _provider().complete([Message(role="user", content="hi")])


def test_schema_nullable_anyof_and_type_list_preserved():
    nullable_ref = {
        "$defs": {"Note": {"type": "object", "properties": {"text": {"type": "string"}}}},
        "type": "object",
        "properties": {
            "note": {"anyOf": [{"$ref": "#/$defs/Note"}, {"type": "null"}]},
            "label": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "tags": {"type": ["array", "null"], "items": {"type": "string"}},
        },
    }
    out = _gemini_schema(nullable_ref)
    note = out["properties"]["note"]
    assert note["type"] == "OBJECT"
    assert note["properties"]["text"]["type"] == "STRING"
    assert note["nullable"] is True
    assert out["properties"]["label"] == {"type": "STRING", "nullable": True}
    tags = out["properties"]["tags"]
    assert tags["type"] == "ARRAY"
    assert tags["nullable"] is True
    assert tags["items"] == {"type": "STRING"}


def test_schema_recursive_reference_does_not_recurse_forever():
    recursive = {
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}},
                },
            }
        },
        "$ref": "#/$defs/Node",
    }
    out = _gemini_schema(recursive)
    assert out["type"] == "OBJECT"
    assert out["properties"]["name"]["type"] == "STRING"
    assert out["properties"]["children"]["type"] == "ARRAY"


def test_ref_siblings_preserved():
    schema = {
        "$defs": {"Name": {"type": "string"}},
        "$ref": "#/$defs/Name",
        "description": "A name",
    }
    assert _gemini_schema(schema) == {"type": "STRING", "description": "A name"}


def test_function_call_ids_synthetic_when_absent(monkeypatch):
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"functionCall": {"name": "one", "args": {}}},
                        {"functionCall": {"name": "two", "args": {}}},
                        {"functionCall": {"id": "upstream-id", "name": "three", "args": {}}},
                    ]
                },
                "finishReason": "STOP",
            }
        ]
    }
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResponse(payload))
    resp = _provider().complete([Message(role="user", content="go")])
    ids = [tc.id for tc in resp.tool_calls]
    assert all(ids)
    assert len(set(ids)) == 3
    assert ids[0].startswith("gemini_call_")
    assert ids[1].startswith("gemini_call_")
    assert ids[2] == "upstream-id"
    assert resp.tool_calls[0].metadata.get("gemini_id_present") is not True
    assert resp.tool_calls[2].metadata.get("gemini_id_present") is True

    # Synthetic IDs are not sent back to Gemini as functionCall ids.
    contents, _ = _provider()._gemini_contents(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id=ids[0], name="one", arguments={})],
            )
        ]
    )
    assert "id" not in contents[0]["parts"][0]["functionCall"]


def test_stream_synthetic_ids_and_missing_finish_reason(monkeypatch):
    lines = [
        json.dumps(
            {"candidates": [{"content": {"parts": [{"functionCall": {"name": "fn", "args": {}}}]}}]}
        ),
        json.dumps({"usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2}}),
    ]
    payload = ("\n".join(lines) + "\n").encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResponse(payload))
    chunks = list(_provider().stream([Message(role="user", content="go")]))
    assert chunks[0].finish_reason is None
    assert chunks[-1].finish_reason is None


def test_stream_closes_response_when_generator_closed(monkeypatch):
    responses: list[FakeResponse] = []

    def fake_urlopen(req, timeout=None):
        line = json.dumps(
            {"candidates": [{"content": {"parts": [{"text": "first"}]}, "finishReason": "STOP"}]}
        )
        resp = FakeResponse((line + "\n").encode())
        responses.append(resp)
        return resp

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    gen = _provider().stream([Message(role="user", content="hi")])
    first = next(gen)
    assert first.delta == "first"
    gen.close()
    assert responses[0].closed is True


def test_stream_function_call_emitted_with_synthetic_id(monkeypatch):
    lines = [
        json.dumps(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"functionCall": {"name": "fn", "args": {"a": 1}}}]},
                        "finishReason": "STOP",
                    }
                ]
            }
        )
    ]
    payload = ("\n".join(lines) + "\n").encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: FakeResponse(payload))
    chunks = list(_provider().stream([Message(role="user", content="go")]))
    call_chunks = [c for c in chunks if c.tool_calls]
    assert call_chunks
    call = call_chunks[0].tool_calls[0]
    assert call.id.startswith("gemini_call_")
    assert call.name == "fn"
    assert call.arguments == {"a": 1}
