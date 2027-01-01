"""Dual-protocol tests for SSE, AI tools/schema/providers, agents, and MCP."""

from __future__ import annotations

import asyncio
import io
import json
from dataclasses import dataclass
from typing import Annotated
from unittest.mock import patch

import pytest

from slowfw import (
    Agent,
    Depends,
    EventSourceResponse,
    InMemoryStore,
    LLMResponse,
    MCPServer,
    Message,
    MockLLMProvider,
    OpenAICompatibleProvider,
    Query,
    SlowAPI,
    SSEEvent,
    TokenBudget,
    ToolAnnotations,
    ToolCall,
    ToolRegistry,
    Usage,
    injectable,
    tool,
)
from slowfw.ai import (
    LLMProviderError,
    extract_json_block,
    parse_docstring_params,
    parse_structured_output,
    schema_from_callable,
)
from slowfw.concurrency import _LoopThread, shutdown_loop_thread
from slowfw.exceptions import ConfigurationError
from slowfw.sse import format_sse, parse_sse_lines
from slowfw.testing import TestClient


@dataclass
class WeatherReport:
    city: str
    temp_c: int
    summary: str


class _SampleRepo:
    pass


@injectable()
class _SampleMultiplier:
    factor = 3


class TestSSE:
    def test_sse_roundtrip_wire_encoding(self) -> None:
        raw = SSEEvent(
            event="token", id="42", retry=1500, comment="ping", data={"delta": "hi\nthere"}
        ).encode()
        parsed = list(parse_sse_lines(raw.splitlines(keepends=True)))
        assert len(parsed) == 1
        assert parsed[0].event == "token"
        assert parsed[0].id == "42"
        assert parsed[0].retry == 1500
        assert parsed[0].comment == "ping"
        assert json.loads(str(parsed[0].data)) == {"delta": "hi\nthere"}

        assert SSEEvent().encode() == b": keepalive\n\n"
        assert format_sse(b"data: raw\n\n") == b"data: raw\n\n"
        assert b"data: hello" in format_sse(b"hello")
        assert b"data: hi" in format_sse("hi")

    def test_sse_endpoint_works_on_both_protocols(self, make_client) -> None:
        app = SlowAPI()

        @app.get("/stream")
        def stream() -> EventSourceResponse:
            def gen():
                yield SSEEvent(event="token", data={"text": "Hello"}, id="1")
                yield {"text": " world"}

            return EventSourceResponse(gen(), retry=2000)

        @app.get("/astream")
        async def astream() -> EventSourceResponse:
            async def agen():
                yield SSEEvent(event="delta", data={"n": 1})

            return EventSourceResponse(agen(), retry=1000, headers={"x-custom": "1"})

        client = make_client(app)
        resp = client.get("/stream")
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        assert resp.headers["x-accel-buffering"] == "no"
        events = list(parse_sse_lines(resp.text.splitlines()))
        assert events[0].retry == 2000
        assert events[1].event == "token"
        assert json.loads(str(events[1].data)) == {"text": "Hello"}
        assert json.loads(str(events[2].data)) == {"text": " world"}

        aresp = client.get("/astream")
        assert aresp.status_code == 200
        assert aresp.headers["x-custom"] == "1"
        aevents = list(parse_sse_lines(aresp.text.splitlines()))
        assert aevents[0].retry == 1000
        assert aevents[1].event == "delta"

    def test_sync_sse_stays_loop_free_on_wsgi(self) -> None:
        shutdown_loop_thread()
        app = SlowAPI()

        @app.get("/sync-sse")
        def sync_sse() -> EventSourceResponse:
            return EventSourceResponse(iter([SSEEvent(event="ping", data="ok")]))

        resp = TestClient(app, protocol="wsgi").get("/sync-sse")
        assert resp.status_code == 200
        assert _LoopThread._instance is None


class TestAISchemaAndTools:
    def test_schema_skips_injected_params_and_parses_docstrings(self) -> None:
        def get_user_id() -> str:
            return "u-1"

        def search_items(
            query: Annotated[str, Query(min_length=2, description="Search query")],
            repo: _SampleRepo,
            limit: int = 10,
            uid: str = Depends(get_user_id),
        ) -> list[str]:
            """Find matching catalog items.

            Args:
                limit (int): Maximum number of results.
            """
            return [query]

        schema = schema_from_callable(search_items, container_tokens=[_SampleRepo])
        props = schema.input_schema["properties"]
        assert set(props.keys()) == {"query", "limit"}
        assert schema.input_schema["required"] == ["query"]
        assert props["query"]["minLength"] == 2
        assert props["query"]["description"] == "Search query"
        assert props["limit"]["description"] == "Maximum number of results."
        assert set(schema.injected.keys()) == {"repo", "uid"}

    def test_parse_docstring_and_json_block_edges(self) -> None:
        desc, params = parse_docstring_params("Do work.\n\n:param x: Value.\n:return: Out.")
        assert desc == "Do work."
        assert params == {"x": "Value."}
        assert parse_docstring_params(None) == ("", {})
        assert extract_json_block('prefix {"a": 1} suffix') == '{"a": 1}'
        assert extract_json_block("prefix [1, 2] suffix") == "[1, 2]"

    def test_parse_structured_output_from_fenced_json(self) -> None:
        text = (
            'Here is the report:\n```json\n{"city": "Tokyo", "temp_c": 24, "summary": "Clear"}\n```'
        )
        parsed = parse_structured_output(text, WeatherReport)
        assert isinstance(parsed, WeatherReport)
        assert parsed == WeatherReport(city="Tokyo", temp_c=24, summary="Clear")

        with pytest.raises(Exception, match="validation"):
            parse_structured_output("not json", WeatherReport)

    def test_tool_exports_and_execution_errors(self) -> None:
        @tool(annotations=ToolAnnotations(title="Add", read_only_hint=True))
        def add(a: int, b: int) -> int:
            """Add two integers."""
            return a + b

        @tool()
        def boom(x: int) -> int:
            raise ValueError("explode")

        assert add.to_openai_schema()["type"] == "function"
        assert add.to_anthropic_schema()["input_schema"]["type"] == "object"
        assert add.to_gemini_schema()["parameters"]["type"] == "object"
        mcp = add.to_mcp_schema()
        assert mcp["annotations"]["readOnlyHint"] is True
        assert add.invoke_sync({"a": "2", "b": 3}).content == 5
        assert add.invoke_sync({"a": "bad"}).is_error is True
        assert "explode" in boom.invoke_sync({"x": 1}).content

        reg = ToolRegistry([add])
        assert "add" in reg
        assert len(reg) == 1
        assert len(reg.to_openai_schemas()) == 1
        assert len(reg.to_anthropic_schemas()) == 1
        assert len(reg.to_gemini_schemas()) == 1
        with pytest.raises(ConfigurationError, match="Duplicate tool"):
            reg.register(add)

    def test_tool_async_timeout(self) -> None:
        @tool(timeout=0.01)
        async def slow() -> str:
            await asyncio.sleep(1.0)
            return "late"

        res = asyncio.run(slow.invoke({}))
        assert res.is_error is True
        assert "timed out" in res.content

    def test_token_budget_enforces_limits(self) -> None:
        b1 = TokenBudget(max_total_tokens=20)
        b1.record(Usage(input_tokens=5, output_tokens=5))
        with pytest.raises(LLMProviderError, match="Total token budget exceeded"):
            b1.record(Usage(input_tokens=8, output_tokens=5))

        with pytest.raises(LLMProviderError, match="Input token budget exceeded"):
            TokenBudget(max_input_tokens=5).record(Usage(input_tokens=6))
        with pytest.raises(LLMProviderError, match="Output token budget exceeded"):
            TokenBudget(max_output_tokens=5).record(Usage(output_tokens=6))

    def test_openai_compatible_provider_complete_and_stream(self) -> None:
        with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
            OpenAICompatibleProvider(api_key="", base_url="https://api.openai.com/v1")

        provider = OpenAICompatibleProvider(
            model="test-model", api_key="sk-test", base_url="http://localhost:11434/v1"
        )

        class _FakeResp:
            def __init__(self, body: bytes) -> None:
                self._buf = io.BytesIO(body)
                self.closed = False

            def read(self) -> bytes:
                return self._buf.read()

            def __iter__(self):
                return iter(self._buf)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.closed = True
                self._buf.close()

        complete_payload = json.dumps(
            {
                "model": "test-model",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "thinking",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "function": {"name": "ping", "arguments": '{"a": 1}'},
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            }
        ).encode()

        with patch("urllib.request.urlopen", return_value=_FakeResp(complete_payload)):
            resp = provider.complete(
                [Message(role="user", content="hi", tool_calls=[ToolCall(id="x", name="f")])],
                tools=[{"type": "function", "function": {"name": "ping"}}],
                temperature=0.2,
                max_tokens=100,
                response_format={"type": "json_object"},
            )
        assert resp.content == "thinking"
        assert resp.tool_calls[0].name == "ping"
        assert resp.tool_calls[0].arguments == {"a": 1}
        assert resp.usage.total_tokens == 18

        sse_payload = (
            b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"lo","tool_calls":[{"index":0,"id":"c1","function":{"name":"fn","arguments":"{\\"k\\":1}"}}]},"finish_reason":"tool_calls"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        fake_resp = _FakeResp(sse_payload)
        with patch("urllib.request.urlopen", return_value=fake_resp):
            chunks = list(provider.stream([Message(role="user", content="hi")]))
        assert fake_resp.closed
        assert "".join(c.delta for c in chunks) == "Hello"
        assert chunks[-1].tool_calls[0].arguments == {"k": 1}

    def test_openai_streaming_fixture_interleaved_tool_calls(self) -> None:
        """Cover interleaved tool-call fragments, usage-only events, empty choices, DONE."""
        provider = OpenAICompatibleProvider(
            model="test-model", api_key="sk-test", base_url="http://localhost:11434/v1"
        )

        class _FakeResp:
            def __init__(self, body: bytes) -> None:
                self._buf = io.BytesIO(body)
                self.closed = False

            def read(self) -> bytes:
                return self._buf.read()

            def __iter__(self):
                return iter(self._buf)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.closed = True
                self._buf.close()

        # Interleaved fragments across two tool calls + usage-only event + empty choices + DONE
        # Build payload via json to avoid escaping issues
        import json as _j

        _events = [
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c1",
                                    "function": {"name": "fn", "arguments": '{"k":'},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 1,
                                    "id": "c2",
                                    "function": {"name": "gn", "arguments": '{"v":'},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}}
                ]
            },
            {
                "choices": [
                    {"delta": {"tool_calls": [{"index": 1, "function": {"arguments": "2}"}}]}}
                ]
            },
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ]
        sse_payload = b""
        for _ev in _events:
            sse_payload += ("data: " + _j.dumps(_ev) + "\n\n").encode()
        sse_payload += b"data: [DONE]\n\n"
        fake_resp = _FakeResp(sse_payload)
        with patch("urllib.request.urlopen", return_value=fake_resp):
            chunks = list(provider.stream([Message(role="user", content="hi")]))
        assert fake_resp.closed
        # Content deltas
        assert "".join(c.delta for c in chunks) == "Hello"
        # Tool calls assembled
        # Find chunk with tool_calls
        tool_chunk = [c for c in chunks if c.tool_calls]
        assert len(tool_chunk) == 1
        assert len(tool_chunk[0].tool_calls) == 2
        assert tool_chunk[0].tool_calls[0].id == "c1"
        assert tool_chunk[0].tool_calls[0].name == "fn"
        assert tool_chunk[0].tool_calls[0].arguments == {"k": 1}
        assert tool_chunk[0].tool_calls[1].id == "c2"
        assert tool_chunk[0].tool_calls[1].name == "gn"
        assert tool_chunk[0].tool_calls[1].arguments == {"v": 2}
        # Usage emitted
        usage_chunks = [c for c in chunks if c.usage is not None]
        assert len(usage_chunks) >= 1
        # DONE terminated (no extra chunks after)
        assert chunks[-1].finish_reason == "tool_calls" or chunks[-1].usage is not None

    def test_openai_streaming_fixture_usage_only_and_empty(self) -> None:
        """Cover usage-only events and empty choices without crash."""
        provider = OpenAICompatibleProvider(
            model="test-model", api_key="sk-test", base_url="http://localhost:11434/v1"
        )

        class _FakeResp:
            def __init__(self, body: bytes) -> None:
                self._buf = io.BytesIO(body)
                self.closed = False

            def read(self) -> bytes:
                return self._buf.read()

            def __iter__(self):
                return iter(self._buf)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.closed = True
                self._buf.close()

        sse_payload = (
            b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
            b'data: {"choices":[]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1}}\n\n'
            b"data: [DONE]\n\n"
        )
        fake_resp = _FakeResp(sse_payload)
        with patch("urllib.request.urlopen", return_value=fake_resp):
            chunks = list(provider.stream([Message(role="user", content="hi")]))
        assert fake_resp.closed
        assert "".join(c.delta for c in chunks) == "Hi"
        usage_chunks = [c for c in chunks if c.usage is not None]
        assert len(usage_chunks) == 1
        assert usage_chunks[0].usage.total_tokens == 3

    def test_openai_streaming_fixture_done_terminates(self) -> None:
        """Ensure [DONE] terminates the stream and no real requests are made."""
        provider = OpenAICompatibleProvider(
            model="test-model", api_key="sk-test", base_url="http://localhost:11434/v1"
        )

        class _FakeResp:
            def __init__(self, body: bytes) -> None:
                self._buf = io.BytesIO(body)
                self.closed = False

            def read(self) -> bytes:
                return self._buf.read()

            def __iter__(self):
                return iter(self._buf)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.closed = True
                self._buf.close()

        sse_payload = (
            b'data: {"choices":[{"delta":{"content":"A"}}]}\n\n'
            b"data: [DONE]\n\n"
            b'data: {"choices":[{"delta":{"content":"B"}}]}\n\n'
        )
        fake_resp = _FakeResp(sse_payload)
        with patch("urllib.request.urlopen", return_value=fake_resp):
            chunks = list(provider.stream([Message(role="user", content="hi")]))
        assert fake_resp.closed
        assert "".join(c.delta for c in chunks) == "A"

    def test_mock_provider_streaming_and_exhaustion(self) -> None:
        mock = MockLLMProvider(responses=["one two"])
        chunks = list(mock.stream([Message(role="user", content="hi")]))
        assert "".join(c.delta for c in chunks) == "one two"
        with pytest.raises(LLMProviderError, match="exhausted"):
            mock.complete([Message(role="user", content="again")])


class TestAgentRuntime:
    def test_agent_executes_tool_loop_and_structured_output(self, make_client) -> None:
        def get_temp(city: str) -> dict:
            """Return temperature for city."""
            return {"city": city, "temp_c": 21}

        provider = MockLLMProvider(
            handler=lambda messages, _tools: (
                LLMResponse(
                    content="",
                    tool_calls=[ToolCall(id="c1", name="get_temp", arguments={"city": "Paris"})],
                    usage=Usage(input_tokens=10, output_tokens=5),
                )
                if not any(m.role == "tool" for m in messages)
                else LLMResponse(
                    content='{"city": "Paris", "temp_c": 21, "summary": "Mild"}',
                    usage=Usage(input_tokens=15, output_tokens=10),
                )
            )
        )
        memory = InMemoryStore(max_messages=10, max_sessions=2)
        agent = Agent(
            name="weather",
            provider=provider,
            instructions="Answer weather questions.",
            tools=[get_temp],
            memory=memory,
            output_type=WeatherReport,
            max_tokens=100,
        )

        app = SlowAPI()
        app.mount_agent(agent, path="/agents/weather")

        client = make_client(app)
        resp = client.post(
            "/agents/weather", json={"prompt": "Weather in Paris?", "session_id": "s1"}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed"
        assert body["output"] == {"city": "Paris", "temp_c": 21, "summary": "Mild"}
        assert len(body["steps"]) == 2
        assert body["usage"]["total_tokens"] == 40
        assert len(memory.load("s1")) >= 2
        memory.clear("s1")
        assert memory.load("s1") == []

        stream_resp = client.post("/agents/weather/stream", json={"prompt": "Weather in Paris?"})
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        event_names = [e.event for e in parse_sse_lines(stream_resp.text.splitlines())]
        assert "run_start" in event_names
        assert "tool_call" in event_names
        assert "tool_result" in event_names
        assert "done" in event_names

        assert client.post("/agents/weather", json={}).status_code == 400

    def test_agent_guardrails_loop_budget_approval_and_max_steps(self) -> None:
        def dangerous(action: str) -> str:
            return f"ran:{action}"

        # Approval denied
        denied_agent = Agent(
            name="ops",
            provider=MockLLMProvider(
                responses=[
                    LLMResponse(
                        tool_calls=[
                            ToolCall(id="1", name="dangerous", arguments={"action": "drop"})
                        ]
                    ),
                ]
            ),
            tools=[ToolRegistry().register(dangerous, require_approval=True)],
            approval_hook=lambda _tc, _t: False,
        )
        assert denied_agent.run_sync("drop it").status == "approval_required"

        # Approval granted
        allowed_agent = Agent(
            name="ops2",
            provider=MockLLMProvider(
                responses=[
                    LLMResponse(
                        tool_calls=[ToolCall(id="1", name="dangerous", arguments={"action": "ok"})]
                    ),
                    LLMResponse(content="done"),
                ]
            ),
            tools=[ToolRegistry().register(dangerous, require_approval=True)],
            approval_hook=lambda _tc, _t: True,
        )
        assert allowed_agent.run_sync("ok").status == "completed"

        # Loop detection + max_steps
        loop_agent = Agent(
            name="looper",
            provider=MockLLMProvider(
                handler=lambda _m, _t: LLMResponse(
                    tool_calls=[ToolCall(id="1", name="unknown", arguments={})]
                )
            ),
            max_steps=2,
        )
        res = loop_agent.run_sync("loop")
        assert res.status == "max_steps"

        # Budget exceeded
        budget_agent = Agent(
            name="expensive",
            provider=MockLLMProvider(
                responses=[
                    LLMResponse(content="hi", usage=Usage(input_tokens=50, output_tokens=50))
                ]
            ),
            max_tokens=10,
        )
        assert budget_agent.run_sync("hi").status == "budget_exceeded"

    def test_agent_retries_invalid_structured_output_and_fails_cleanly(self) -> None:
        provider = MockLLMProvider(
            responses=[
                "not json at all",
                '{"city": "Berlin", "temp_c": 18, "summary": "Windy"}',
            ]
        )
        agent = Agent(name="fmt", provider=provider, output_type=WeatherReport)
        res = agent.run_sync("Berlin weather")
        assert res.status == "completed"
        assert res.output == WeatherReport(city="Berlin", temp_c=18, summary="Windy")

        failing = Agent(
            name="fmt2",
            provider=MockLLMProvider(responses=["bad1", "bad2"]),
            output_type=WeatherReport,
            max_output_retries=1,
        )
        assert failing.run_sync("hi").status == "error"

    def test_agent_as_tool_composition(self) -> None:
        child = Agent(name="math", provider=MockLLMProvider(responses=["42"]))
        sub_tool = child.as_tool()
        result = sub_tool.invoke_sync({"prompt": "What is 6 * 7?"})
        assert result.is_error is False
        assert result.content == "42"


class TestMCPServer:
    def _build_app(self) -> SlowAPI:
        app = SlowAPI(title="Demo MCP", version="1.2.3", providers=[_SampleMultiplier])

        @app.tool()
        def multiply(x: int, mult: _SampleMultiplier) -> dict:
            """Multiply x by the configured factor."""
            return {"result": x * mult.factor}

        @app.resource("doc://{slug}", mime_type="text/markdown")
        def get_doc(slug: str) -> str:
            """Return markdown documentation."""
            return f"# {slug}"

        @app.resource("config://version", mime_type="application/json")
        def get_version() -> dict:
            return {"version": "1.2.3"}

        @app.resource("bin://blob", mime_type="application/octet-stream")
        def get_blob() -> bytes:
            return b"\x01\x02\x03"

        @app.prompt()
        def review_prompt(code: str, focus: str = "security") -> str:
            """Build a code review prompt."""
            return f"Review this code for {focus}:\n{code}"

        app.enable_ai_discovery("/llms.txt")
        return app

    def test_mcp_streamable_http_full_lifecycle(self, make_client) -> None:
        app = self._build_app()
        client = make_client(app)

        # Initialize & session header
        init = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "clientInfo": {"name": "pytest"}},
            },
        )
        assert init.status_code == 200
        sid = init.headers["mcp-session-id"]
        assert init.json()["result"]["protocolVersion"] == "2025-06-18"
        assert "tools" in init.json()["result"]["capabilities"]

        # Notification returns 202 with empty body
        notif = client.post(
            "/mcp",
            headers={"mcp-session-id": sid},
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert notif.status_code == 202

        # Logging level
        lvl = client.post(
            "/mcp",
            headers={"mcp-session-id": sid},
            json={
                "jsonrpc": "2.0",
                "id": 20,
                "method": "logging/setLevel",
                "params": {"level": "debug"},
            },
        )
        assert lvl.json()["result"] == {}
        bad_lvl = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 21,
                "method": "logging/setLevel",
                "params": {"level": "nope"},
            },
        )
        assert bad_lvl.json()["error"]["code"] == -32602

        # Tools list & call (verifies DI injection + schema omission of `mult`)
        tools_list = client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        ).json()
        assert list(tools_list["result"]["tools"][0]["inputSchema"]["properties"].keys()) == ["x"]

        call = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "multiply", "arguments": {"x": 7}},
            },
        ).json()
        assert call["result"]["isError"] is False
        assert call["result"]["structuredContent"] == {"result": 21}

        # Resources (static, json, binary blob, template, missing)
        res_list = client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 4, "method": "resources/list"}
        ).json()
        assert len(res_list["result"]["resources"]) == 2
        tpl_list = client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 5, "method": "resources/templates/list"}
        ).json()
        assert tpl_list["result"]["resourceTemplates"][0]["uriTemplate"] == "doc://{slug}"

        read_tpl = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 6,
                "method": "resources/read",
                "params": {"uri": "doc://intro"},
            },
        ).json()
        assert read_tpl["result"]["contents"][0]["text"] == "# intro"

        read_json = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 61,
                "method": "resources/read",
                "params": {"uri": "config://version"},
            },
        ).json()
        assert json.loads(read_json["result"]["contents"][0]["text"]) == {"version": "1.2.3"}

        read_blob = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 62,
                "method": "resources/read",
                "params": {"uri": "bin://blob"},
            },
        ).json()
        assert read_blob["result"]["contents"][0]["blob"] == "AQID"

        read_miss = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 63,
                "method": "resources/read",
                "params": {"uri": "missing://x"},
            },
        ).json()
        assert read_miss["error"]["code"] == -32002

        # Prompts
        plist = client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 70, "method": "prompts/list"}
        ).json()
        assert plist["result"]["prompts"][0]["name"] == "review_prompt"
        prompt_res = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 7,
                "method": "prompts/get",
                "params": {"name": "review_prompt", "arguments": {"code": "x = 1"}},
            },
        ).json()
        assert "security" in prompt_res["result"]["messages"][0]["content"]["text"]

        # Batch & error handling
        batch = client.post(
            "/mcp",
            json=[
                {"jsonrpc": "2.0", "id": 100, "method": "ping"},
                {"jsonrpc": "2.0", "id": 101, "method": "no/such/method"},
            ],
        ).json()
        assert len(batch) == 2
        assert batch[1]["error"]["code"] == -32601

        bad_json = client.post(
            "/mcp", data="{not json", headers={"content-type": "application/json"}
        )
        assert bad_json.status_code == 400
        assert bad_json.json()["error"]["code"] == -32700

        # Streamable HTTP SSE accept mode & GET endpoint
        sse_call = client.post(
            "/mcp",
            headers={"accept": "text/event-stream"},
            json={"jsonrpc": "2.0", "id": 8, "method": "ping"},
        )
        assert sse_call.status_code == 200
        assert "text/event-stream" in sse_call.headers["content-type"]
        evs = list(parse_sse_lines(sse_call.text.splitlines()))
        assert json.loads(str(evs[0].data))["result"] == {}

        get_sse = client.get("/mcp", headers={"mcp-session-id": sid})
        assert get_sse.status_code == 200
        assert "text/event-stream" in get_sse.headers["content-type"]

        # Manifest & llms.txt discovery
        manifest = client.get("/.well-known/mcp.json").json()
        assert manifest["name"] == "Demo MCP"
        assert manifest["tools"][0]["name"] == "multiply"
        llms = client.get("/llms.txt")
        assert llms.status_code == 200
        assert "multiply" in llms.text

        # Delete session
        assert client.delete("/mcp", headers={"mcp-session-id": sid}).status_code == 204

    def test_mcp_origin_and_session_protection(self, make_client) -> None:
        app = SlowAPI()
        mcp = MCPServer(
            name="secure", allowed_origins=["https://trusted.example"], require_session=True
        )
        app.mount_mcp(mcp, path="/mcp")

        client = make_client(app)
        blocked = client.post(
            "/mcp",
            headers={"origin": "https://evil.example"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert blocked.status_code == 403

        no_session = client.post(
            "/mcp",
            headers={"origin": "https://trusted.example"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert no_session.status_code == 404

        init = client.post(
            "/mcp",
            headers={"origin": "https://trusted.example"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        )
        assert init.status_code == 200
        sid = init.headers["mcp-session-id"]

        allowed = client.post(
            "/mcp",
            headers={"origin": "https://trusted.example", "mcp-session-id": sid},
            json={"jsonrpc": "2.0", "id": 2, "method": "ping"},
        )
        assert allowed.status_code == 200

    def test_mcp_stdio_transport(self) -> None:
        mcp = MCPServer(name="stdio-demo", version="0.1.0")

        @mcp.tool()
        def echo(msg: str) -> str:
            return f"echo:{msg}"

        stdin = io.StringIO(
            "{bad json\n"
            + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
            + "\n"
            + json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "echo", "arguments": {"msg": "hi"}},
                }
            )
            + "\n"
        )
        stdout = io.StringIO()
        mcp.run_stdio(stdin=stdin, stdout=stdout)
        lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
        assert len(lines) == 3
        assert lines[0]["error"]["code"] == -32700
        assert lines[1]["id"] == 1
        assert lines[2]["result"]["content"][0]["text"] == "echo:hi"
