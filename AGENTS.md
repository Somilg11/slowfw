# AGENTS.md — Instructions for AI Coding Agents

Welcome! This file helps AI coding agents (Claude Code, Codex, Cursor, Gemini, Copilot, etc.) make safe, idiomatic, mergeable contributions to `slowfw` (SlowAPI).

## Core Rules (Non-Negotiable)

1. **Zero required runtime dependencies**: Never add entries to `[project].dependencies` in `pyproject.toml`. Use the Python standard library or optional extras (`[project.optional-dependencies]`).
2. **Test on both protocols**: Use the `client` or `make_client` fixture from `tests/conftest.py` so every integration test executes on both WSGI and ASGI.
3. **Preserve the loop-free WSGI fast path**: Never introduce a suspending `await` on the synchronous dispatch path. Built-in middleware that only awaits `call_next()` must be decorated with `@never_suspends`.
4. **Analyse at registration, not per request**: Keep `inspect.signature`, `get_type_hints`, regex compilation, and JSON Schema generation out of hot request paths.
5. **Deterministic AI tests**: Never call live LLM APIs in unit or integration tests. Use `MockLLMProvider` or mock `urllib.request.urlopen`.
6. **Errors must name the fix**: Raise `ConfigurationError` with a concrete message telling the user what to change.
7. **Respect the adapter boundary**: Only `src/slowfw/adapters/wsgi.py` and `src/slowfw/adapters/asgi.py` know about transport protocols. Nothing below `app.py` imports from `adapters/`.

## Architecture Map

```
src/slowfw/
├── adapters/         WSGI & ASGI transport adapters (only protocol-specific code)
├── ai/
│   ├── schema.py     JSON Schema compilation & structured output parsing
│   ├── providers.py  LLMProvider protocol, MockLLMProvider, OpenAICompatibleProvider, TokenBudget
│   ├── tools.py      @tool, Tool, ToolAnnotations, ToolResult, ToolRegistry
│   └── agent.py      Agent loop, guardrails, MemoryStore, SSE streaming, as_tool()
├── mcp/
│   └── server.py     JSON-RPC 2.0 MCP server (Streamable HTTP + STDIO) & generate_llms_txt()
├── middleware/       Built-in @never_suspends middleware
├── sse.py            SSEEvent, EventSourceResponse, parse_sse_lines
├── app.py            SlowAPI application object
├── di.py             Scoped DI container (singleton / request / transient)
├── injection.py      Registration-time signature analysis & Resolver
├── routing.py        Trie router ({id:int} and :id syntaxes)
├── validation.py     Coercion, constraints & OpenAPI/JSON Schema generation
└── testing.py        TestClient over real WSGI & ASGI adapters
```

## Verification Commands

Always run these before finishing a change:

```bash
ruff check src tests examples benchmarks scripts
ruff format --check src tests
mypy
python scripts/check_docs_links.py
pytest --cov
```

Check every example passes route validation:

```bash
for example in examples/*/; do
  if [ -f "$example/main.py" ]; then
    (cd "$example" && python -m slowfw check main:app)
  fi
done
```

## When Adding AI / Agent / MCP Features

- Reuse `slowfw.validation` for coercion and JSON Schema generation.
- Keep `stdout` strictly pure JSON-RPC in `MCPServer.run_stdio()` — always send logs to `stderr`.
- Keep MCP tools, resources, and prompts compatible with both Streamable HTTP (WSGI & ASGI) and STDIO.
- Document public API changes under `docs/` and add a bullet under `## [Unreleased]` in `CHANGELOG.md`.
- Keep coverage at or above the gate (`fail_under = 85` in `pyproject.toml`).
