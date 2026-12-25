#!/usr/bin/env bash
# Idempotently create repository labels and curated open-source roadmap issues.
# Requires GitHub CLI (`gh`) authenticated against Somilg11/slowfw.
#
# Usage:
#   brew install gh && gh auth login
#   bash scripts/create_github_issues.sh
set -euo pipefail

REPO="${GITHUB_REPO:-Somilg11/slowfw}"

if ! command -v gh >/dev/null 2>&1; then
  echo "Error: gh (GitHub CLI) is not installed. Install via 'brew install gh' and run 'gh auth login'." >&2
  exit 1
fi

echo "==> Ensuring labels on ${REPO}"
create_label() {
  local name="$1" color="$2" desc="$3"
  gh label create "$name" --repo "$REPO" --color "$color" --description "$desc" --force
}

create_label "ai" "6f42c1" "LLM providers, tools, structured outputs, and agent runtime"
create_label "mcp" "0e8a16" "Model Context Protocol server, transports, and manifests"
create_label "security" "b60205" "Security hardening, guardrails, and auth hooks"
create_label "observability" "1d76db" "Tracing, metrics, structured logs, and evals"
create_label "performance" "fbca04" "Benchmarks and fast-path optimizations"
create_label "testing" "5319e7" "Coverage, parity, and integration tests"
create_label "good first issue" "7057ff" "Good starting task for new contributors"
create_label "help wanted" "008672" "Open for community pull requests"
create_label "enhancement" "a2eeef" "New feature or request"
create_label "docs" "0075ca" "Improvements or additions to documentation"

existing_titles="$(gh issue list --repo "$REPO" --state all --limit 200 --json title --jq '.[].title')"

create_issue() {
  local title="$1" labels="$2" body="$3"
  if printf '%s\n' "$existing_titles" | grep -Fxq "$title"; then
    echo "skip: $title (already exists)"
    return
  fi
  echo "create: $title"
  gh issue create --repo "$REPO" --title "$title" --label "$labels" --body "$body"
}

echo "==> Creating issues on ${REPO}"

create_issue \
  "Add native Anthropic Messages API provider (zero-dep stdlib)" \
  "enhancement,ai,help wanted" \
  "Implement \`AnthropicProvider\` in \`src/slowfw/ai/providers.py\` using stdlib \`urllib.request\` (zero required dependencies).

### Acceptance criteria
- Implements \`LLMProvider\` (\`complete\`, \`acomplete\`, \`stream\`, \`astream\`)
- Maps \`ToolRegistry.to_anthropic_schemas()\` and tool_use / tool_result blocks
- Tracks token \`Usage\` accurately
- Tested deterministically by mocking \`urllib.request.urlopen\` (no live API calls)
- Documented in \`docs/guide/llms.md\`"

create_issue \
  "Add native Google Gemini API provider (zero-dep stdlib)" \
  "enhancement,ai,help wanted" \
  "Implement \`GeminiProvider\` in \`src/slowfw/ai/providers.py\` using stdlib \`urllib.request\` (zero required dependencies).

### Acceptance criteria
- Implements \`LLMProvider\` (\`complete\`, \`acomplete\`, \`stream\`, \`astream\`)
- Maps \`ToolRegistry.to_gemini_schemas()\` and functionCall / functionResponse parts
- Supports SSE streaming and structured JSON output
- Tested deterministically with mocked HTTP responses
- Documented in \`docs/guide/llms.md\`"

create_issue \
  "Add Agent tracing hooks and OpenTelemetry-compatible span fields" \
  "enhancement,ai,observability" \
  "Extend \`Agent\` and \`slowfw.logging\` to emit structured trace/span fields (\`trace_id\`, \`span_id\`, \`parent_span_id\`, \`run_id\`, \`step\`, \`tool_name\`, \`input_tokens\`, \`output_tokens\`, \`latency_ms\`) with zero required dependencies.

### Acceptance criteria
- Opt-in hooks compatible with both WSGI and ASGI
- Emits W3C \`traceparent\` correlation when present on incoming requests
- Covered by unit and dual-protocol integration tests"

create_issue \
  "Add MCP auth/guard helpers and per-tool authorization metadata" \
  "enhancement,mcp,security" \
  "Enable reusing SlowAPI guards and \`@roles(...)\` metadata per MCP tool, resource, and prompt so multi-tenant MCP servers can enforce authorization cleanly.

### Acceptance criteria
- Support attaching guards or role checks to \`@app.tool()\` / \`MCPServer.tool()\`
- Return clean JSON-RPC error / \`isError\` without leaking internal details
- Dual-protocol tests covering authorized and unauthorized calls"

create_issue \
  "Add MCP notifications/tools/list_changed and resource subscriptions over SSE" \
  "enhancement,mcp" \
  "Support dynamic MCP updates over the existing Streamable HTTP \`GET /mcp\` SSE endpoint.

### Acceptance criteria
- Thread-safe subscriber registry with clean disconnect cleanup
- Emit \`notifications/tools/list_changed\` when tools are added/removed dynamically
- Optional \`resources/subscribe\` and \`resources/unsubscribe\` handlers
- Verified on both WSGI and ASGI"

create_issue \
  "Add SQLite MemoryStore (stdlib) and optional Redis MemoryStore adapter" \
  "enhancement,ai,good first issue" \
  "Add a zero-dependency \`SQLiteMemoryStore\` (using stdlib \`sqlite3\`) alongside \`InMemoryStore\`, plus an optional \`slowfw.contrib.redis\` adapter.

### Acceptance criteria
- Satisfies the \`MemoryStore\` protocol (\`load\`, \`save\`, \`clear\`)
- Thread-safe with configurable message retention cap
- Unit tests covering persistence across store instances"

create_issue \
  "Add 'slowfw eval' CLI runner for deterministic agent evaluations" \
  "enhancement,ai,testing" \
  "Add \`slowfw eval <module:agent> --dataset evals.jsonl\` to score agent accuracy, tool selection, latency, token usage, and structured output validity in CI.

### Acceptance criteria
- Zero required dependencies (stdlib JSONL + assertions)
- Machine-readable JSON report output and non-zero exit code on threshold failure
- Documented in \`docs/guide/llms.md\` and \`docs/reference/cli.md\`"

create_issue \
  "Add retry, exponential backoff, and fallback chain wrapper for LLMProvider" \
  "enhancement,ai,help wanted" \
  "Provide a composable \`ResilientProvider\` wrapping one or more \`LLMProvider\` instances with configurable retries on 429/5xx, jittered backoff, and automatic model fallback.

### Acceptance criteria
- Zero required dependencies
- Honors \`TokenBudget\` and respects cancellation on async paths
- Tested deterministically with flaky mock providers"

create_issue \
  "Add runtime response-model validation in debug=True mode" \
  "enhancement,testing" \
  "Validate handler return values against declared return annotations / \`response_model\` when \`debug=True\` so contract drift is caught immediately during development without adding production overhead.

### Acceptance criteria
- Opt-in (disabled when \`debug=False\`)
- Preserves the loop-free WSGI fast path
- Dual-protocol tests for matching and mismatched responses"

create_issue \
  "Add distributed Redis RateLimitStore in slowfw.contrib.redis" \
  "enhancement,security,help wanted" \
  "Provide an optional Redis-backed implementation of \`RateLimitStore\` so multi-worker deployments share accurate rate-limit windows.

### Acceptance criteria
- Lives under \`src/slowfw/contrib/redis.py\` behind an optional extra
- Raises a clear \`ConfigurationError\` naming the install command when \`redis\` is absent
- Unit tests using a fake Redis client"

create_issue \
  "Add zero-dependency Prometheus text-format metrics middleware" \
  "enhancement,observability,good first issue" \
  "Add \`MetricsMiddleware\` (decorated with \`@never_suspends\`) exposing request count, latency histograms, status codes, AI token counters, and MCP tool invocation metrics in Prometheus exposition format.

### Acceptance criteria
- Zero required dependencies
- Preserves the loop-free WSGI fast path
- Tested on both WSGI and ASGI"

create_issue \
  "Add 'slowfw openapi-diff' CLI gate for breaking schema changes" \
  "enhancement,testing" \
  "Compare the live generated OpenAPI 3.1 schema against a baseline file and fail CI on breaking changes (removed endpoints, newly required fields, changed types).

### Acceptance criteria
- Exit code 1 when \`--fail-on breaking\` detects breaking changes
- Works with both REST OpenAPI and MCP tool schemas
- Covered by unit tests"

create_issue \
  "Raise branch coverage on AI, request, and validation modules above 90%" \
  "testing,good first issue" \
  "Current total branch coverage is 85.8%. Target >90% by adding focused tests for uncovered error/edge branches in:
- \`src/slowfw/ai/providers.py\` (78.1%)
- \`src/slowfw/ai/tools.py\` (78.2%)
- \`src/slowfw/datastructures.py\` (73.8%)
- \`src/slowfw/request.py\` (74.2%)
- \`src/slowfw/validation.py\` (74.5%)
- \`src/slowfw/formparsers.py\` (74.1%)"

create_issue \
  "Add ASGI WebSocket adapter with honest WSGI startup error" \
  "enhancement,help wanted" \
  "Implement \`@app.websocket(...)\` for ASGI deployments (ideal for realtime voice/agent sessions) while failing loudly at startup under WSGI per Invariant I (see \`docs/growth.md\`).

### Acceptance criteria
- Full send/receive/JSON/close/disconnect lifecycle on ASGI
- Explicit \`ConfigurationError\` naming the fix when run under WSGI
- Tests covering ASGI echo, disconnect, and WSGI refusal"

create_issue \
  "Add MCP client setup guide (Claude Desktop, Cursor, VS Code, MCP Inspector)" \
  "docs,mcp,good first issue" \
  "Document step-by-step configuration snippets for connecting popular MCP clients to a \`slowfw\` server over both STDIO (\`slowfw mcp\`) and Streamable HTTP (\`/mcp\`).

### Acceptance criteria
- Verified JSON config snippets for STDIO and HTTP
- Troubleshooting section for \`stderr\` logging and DNS-rebinding \`allowed_origins\`
- Passes \`python scripts/check_docs_links.py\`"

create_issue \
  "Add 'slowfw graph main:app --format mermaid' topology visualizer" \
  "enhancement,docs,good first issue" \
  "Generate a Mermaid diagram of modules, DI providers, HTTP routes, agents, and MCP tools/resources/prompts directly from the running app.

### Acceptance criteria
- Supports \`--format mermaid\` and \`--format json\`
- Zero required dependencies
- Unit tests validating generated diagram output"

echo "==> Done."
