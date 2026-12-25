# Open-Source Issue Backlog

A curated set of production-grade issues to guide SlowAPI (`slowfw`) from `0.2.0`
to `1.0.0` as an AI-first, zero-dependency, dual-protocol framework.

Maintainers can bootstrap all labels and issues on GitHub in one command using
`gh`:

```bash
bash scripts/create_github_issues.sh
```

| # | Title | Labels | Scope |
| --- | --- | --- | --- |
| 1 | Add native Anthropic Messages API provider (zero-dep stdlib) | `enhancement`, `ai`, `help wanted` | `slowfw.ai.providers` |
| 2 | Add native Google Gemini API provider (zero-dep stdlib) | `enhancement`, `ai`, `help wanted` | `slowfw.ai.providers` |
| 3 | Add `AgentMiddleware` / tracing hooks & OpenTelemetry-friendly span fields | `enhancement`, `ai`, `observability` | `slowfw.ai.agent` |
| 4 | Add MCP OAuth / Bearer guard helper and per-tool authorization metadata | `enhancement`, `mcp`, `security` | `slowfw.mcp` |
| 5 | Add MCP `notifications/tools/list_changed` & resource subscriptions over SSE | `enhancement`, `mcp` | `slowfw.mcp` |
| 6 | Add persistent `MemoryStore` reference adapters (SQLite stdlib & optional Redis) | `enhancement`, `ai`, `good first issue` | `slowfw.ai.agent` |
| 7 | Add `slowfw eval` CLI runner for deterministic agent evaluation suites | `enhancement`, `ai`, `testing` | `slowfw.__main__` |
| 8 | Add retry/backoff/circuit-breaker wrapper for `LLMProvider` | `enhancement`, `ai`, `help wanted` | `slowfw.ai.providers` |
| 9 | Add response-model runtime validation in `debug=True` mode | `enhancement`, `testing` | `slowfw.app` |
| 10 | Add distributed Redis `RateLimitStore` in `slowfw.contrib.redis` | `enhancement`, `security`, `help wanted` | `slowfw.middleware` |
| 11 | Add Prometheus text-format metrics middleware (zero-dep, `@never_suspends`) | `enhancement`, `observability`, `good first issue` | `slowfw.middleware` |
| 12 | Add `slowfw openapi-diff` CLI gate for breaking schema changes | `enhancement`, `testing` | `slowfw.__main__` |
| 13 | Raise branch coverage on `ai/providers.py`, `ai/tools.py`, `request.py`, and `validation.py` above 90% | `testing`, `good first issue` | `tests/` |
| 14 | Add ASGI WebSocket adapter with honest WSGI startup failure error | `enhancement`, `help wanted` | `slowfw.adapters` |
| 15 | Add end-to-end MCP Inspector & Claude Desktop / Cursor config guide | `docs`, `mcp`, `good first issue` | `docs/` |
| 16 | Add `slowfw graph main:app --format mermaid` for DI + agent + MCP topology | `enhancement`, `docs`, `good first issue` | `slowfw.__main__` |
