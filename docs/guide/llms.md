# Working with LLMs

This guide covers building production LLM applications with `slowfw` — from
zero-dependency provider setup and streaming tokens over SSE to structured
outputs, budgets, prompt hygiene, security, and deterministic testing.

For MCP servers and the full agent loop, see [AI, Agents & MCP](ai-and-mcp.md).

---

## 1. Zero-Dependency Provider Setup

`OpenAICompatibleProvider` uses Python's standard-library `urllib.request`, so
it works with any API implementing `POST /chat/completions` — with zero extra
packages installed.

### OpenAI

```python
from slowfw import OpenAICompatibleProvider

# Reads OPENAI_API_KEY from the environment automatically.
llm = OpenAICompatibleProvider(model="gpt-4o-mini")
```

### Local models (Ollama / vLLM / LM Studio)

```python
# Ollama
llm = OpenAICompatibleProvider(
    model="llama3.2",
    base_url="http://127.0.0.1:11434/v1",
    require_api_key=False,
)

# vLLM
llm = OpenAICompatibleProvider(
    model="Qwen/Qwen2.5-7B-Instruct",
    base_url="http://vllm.internal:8000/v1",
    api_key="internal-token",
)
```

### Gateways & multi-provider routers (LiteLLM / Groq / Together / OpenRouter)

```python
import os

llm = OpenAICompatibleProvider(
    model="anthropic/claude-3-5-sonnet",
    base_url="https://litellm.internal/v1",
    api_key=os.environ["LITELLM_API_KEY"],
    timeout=90.0,
)
```

### Writing a custom provider

Any object implementing `complete(...)` satisfies the `LLMProvider` protocol:

```python
from slowfw import LLMResponse, Message, Usage

class MyCustomProvider:
    def complete(
        self,
        messages: list[Message],
        *,
        tools=(),
        temperature=None,
        max_tokens=None,
        response_format=None,
    ) -> LLMResponse:
        return LLMResponse(
            content="Hello from custom backend",
            model="custom-v1",
            usage=Usage(input_tokens=8, output_tokens=4),
        )
```

Add `async def acomplete(...)` and `stream(...)` / `astream(...)` for native
async execution and token streaming.

---

## 2. Streaming LLM Tokens Over SSE

Pair `llm.stream()` / `llm.astream()` with `EventSourceResponse` to stream
tokens identically over WSGI and ASGI. `X-Accel-Buffering: no` is set
automatically so nginx flushes deltas immediately.

```python
from slowfw import EventSourceResponse, Message, SSEEvent, SlowAPI

app = SlowAPI()

@app.post("/chat/stream")
async def chat_stream(prompt: str):
    async def events():
        messages = [Message(role="user", content=prompt)]
        async for chunk in llm.astream(messages):
            if chunk.delta:
                yield SSEEvent(event="token", data={"delta": chunk.delta})
            if chunk.usage:
                yield SSEEvent(event="usage", data=chunk.usage.to_dict())
        yield SSEEvent(event="done", data={"ok": True})

    return EventSourceResponse(events())
```

---

## 3. Structured Outputs & Self-Correction

Use standard Python dataclasses, `TypedDict`, or Pydantic models. SlowAPI
compiles their JSON Schema once and validates model outputs using
`parse_structured_output()` (which handles raw JSON and markdown ```` ```json ````
fences):

```python
from dataclasses import dataclass
from slowfw.ai import parse_structured_output

@dataclass
class Sentiment:
    label: str
    score: float
    reasons: list[str]

result = parse_structured_output(raw_llm_text, Sentiment)
```

Inside an `Agent`, set `output_type=Sentiment` and `max_output_retries=2`. If
the model emits invalid JSON or misses required fields, SlowAPI feeds the
structured validation errors back to the model automatically and retries.

---

## 4. Multi-Provider Tool Schemas

Write a tool once with Python types, `Annotated` constraints, and docstrings:

```python
from typing import Annotated
from slowfw import Query, tool

@tool()
def search_docs(
    query: Annotated[str, Query(min_length=2, description="Search phrase")],
    limit: int = 5,
) -> list[str]:
    """Search internal product documentation.

    :param limit: Maximum number of results to return.
    """
    return ["doc-1", "doc-2"]

openai_spec = search_docs.to_openai_schema()
anthropic_spec = search_docs.to_anthropic_schema()
gemini_spec = search_docs.to_gemini_schema()
mcp_spec = search_docs.to_mcp_schema()
```

Export all registered tools from the CLI:

```bash
slowfw tools main:app --format openai
slowfw tools main:app --format anthropic
slowfw tools main:app --format gemini
slowfw tools main:app --format mcp
```

---

## 5. Budgets, Timeouts & Guardrails

Never ship an unbounded LLM loop to production:

- **Token ceilings**: Pass `max_tokens=...` to `Agent(...)`, or use
  `TokenBudget(max_input_tokens=..., max_output_tokens=..., max_total_tokens=...)`
  directly.
- **Step & tool caps**: Configure `max_steps` and `max_tool_calls`.
- **Loop detection**: Keep `detect_loops=True` so repeated identical tool calls
  return a self-correcting error message instead of spinning.
- **Timeouts**: Set `timeout=` on individual `@tool(timeout=10.0)` definitions
  and `timeout_seconds=` on `Agent(...)`.
- **Human-in-the-loop approvals**: Mark sensitive tools with
  `require_approval=True` and supply `approval_hook`.
- **HTTP-layer protection**: Install `RateLimitMiddleware` and
  `TimeoutMiddleware` on your `SlowAPI` app to protect expensive LLM endpoints.

---

## 6. Deterministic Testing with `MockLLMProvider`

Never call live LLM APIs in unit tests or CI. Use `MockLLMProvider` with
scripted responses or a dynamic handler:

```python
from slowfw import Agent, LLMResponse, MockLLMProvider, ToolCall, Usage

provider = MockLLMProvider(
    handler=lambda messages, tools: (
        LLMResponse(
            tool_calls=[ToolCall(id="c1", name="lookup", arguments={"id": "42"})],
            usage=Usage(input_tokens=12, output_tokens=6),
        )
        if not any(m.role == "tool" for m in messages)
        else LLMResponse(
            content="Item 42 is in stock.",
            usage=Usage(input_tokens=20, output_tokens=5),
        )
    )
)

agent = Agent(name="inv", provider=provider, tools=[lookup])
result = agent.run_sync("Check item 42")
assert result.status == "completed"
assert result.usage.total_tokens == 43
```

---

## 7. Security Checklist for LLM & MCP Services

- **Never put secrets in prompts, resources, or tool docstrings.**
- **Treat LLM output as untrusted input**: always validate with
  `parse_structured_output()` / tool argument coercion before passing values to
  databases, shell commands, or downstream APIs.
- **Separate read-only and destructive tools** with `ToolAnnotations` and
  `require_approval=True`.
- **Enable MCP Origin protection** (`allowed_origins=[...]`) and
  `require_session=True` for Streamable HTTP deployments.
- **Inject auth/tenant context via DI** (`Depends`, `Inject`, container tokens)
  so tenant IDs come from verified requests rather than LLM-supplied arguments.
- **Keep `/llms.txt` and `/.well-known/mcp.json` free of internal secrets** —
  enable `enable_ai_discovery()` only when you intend agents to discover your
  public surface.

---

## 8. Making Your Repo Discoverable to LLMs

`slowfw` ships with both:

- [`llms.txt`](https://github.com/Somilg11/slowfw/blob/master/llms.txt) — concise overview of the framework, invariants,
  modules, and CLI for LLM context windows and crawlers.
- [`AGENTS.md`](https://github.com/Somilg11/slowfw/blob/master/AGENTS.md) — rules, architecture map, and verification
  commands for AI coding agents working in this repository.

Your own SlowAPI app can serve a live `/llms.txt` generated straight from your
routes and MCP tools:

```python
app.enable_ai_discovery("/llms.txt")
```
