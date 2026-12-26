# AI, Agents & MCP

SlowAPI (`slowfw`) includes zero-dependency, dual-protocol primitives for
building generative backends, tool-calling agents, and Model Context Protocol
(MCP) servers — using the same Python type annotations, DTOs, and DI container
as your HTTP routes.

## Server-Sent Events (SSE)

`EventSourceResponse` streams token deltas, agent steps, and MCP messages on
both WSGI and ASGI:

```python
from slowfw import EventSourceResponse, SSEEvent, SlowAPI

app = SlowAPI()

@app.get("/tokens")
async def tokens():
    async def generate():
        for word in ["Hello", " ", "world"]:
            yield SSEEvent(event="token", data={"delta": word})
    return EventSourceResponse(generate())
```

## Typed Tools & Multi-Provider Schemas

Decorate any sync or async function with `@app.tool()`. Framework-injected
parameters (`Request`, `Response`, `ExecutionContext`, `BackgroundTasks`,
`Depends`, `Inject`, and registered DI container tokens) are automatically
omitted from the generated JSON Schema:

```python
from slowfw import SlowAPI, ToolAnnotations, injectable

@injectable()
class Catalog:
    def find(self, sku: str) -> dict:
        return {"sku": sku, "price": 19.99}

app = SlowAPI(providers=[Catalog])

@app.tool(annotations=ToolAnnotations(title="Find SKU", read_only_hint=True))
def find_sku(sku: str, catalog: Catalog) -> dict:
    """Look up a product by SKU.

    :param sku: Product SKU code.
    """
    return catalog.find(sku)
```

Export schemas for any provider via CLI:

```bash
slowfw tools main:app --format mcp
slowfw tools main:app --format openai
slowfw tools main:app --format anthropic
slowfw tools main:app --format gemini
```

## Model Context Protocol (MCP)

Using `@app.tool()`, `@app.resource(...)`, or `@app.prompt()` automatically
mounts a Streamable HTTP MCP server at `/mcp` plus discovery metadata at
`/.well-known/mcp.json`.

You can also instantiate and mount `MCPServer` explicitly with DNS-rebinding
protection (`allowed_origins`) and session enforcement (`require_session=True`):

```python
from slowfw import MCPServer, SlowAPI

app = SlowAPI()
mcp = MCPServer(
    name="inventory",
    version="1.0.0",
    allowed_origins=["https://app.example.com"],
    require_session=True,
)
app.mount_mcp(mcp, path="/mcp")
```

Run the same app over STDIO for desktop or CLI MCP clients:

```bash
slowfw mcp main:app --transport stdio
```

Logs are automatically redirected to `stderr` so `stdout` carries pure
JSON-RPC 2.0 frames.

## Agentic Runtime

`Agent` provides a guardrailed, observable tool-calling loop with:

- `max_steps`, `max_tool_calls`, `max_tokens`, and `timeout_seconds`
- Duplicate tool-call loop detection (`detect_loops=True`)
- Human-in-the-loop approval hooks for `require_approval=True` tools
- Structured outputs (`output_type=MyDataclass`) with automatic retry feedback
- Session memory via `MemoryStore` / `InMemoryStore`
- Multi-agent composition via `agent.as_tool()`
- Zero-dependency `OpenAICompatibleProvider` (OpenAI, Ollama, vLLM, LiteLLM,
  Groq, etc.) and deterministic `MockLLMProvider`

Mount an agent for both JSON and SSE streaming endpoints:

```python
app.mount_agent(agent, path="/agents/support")
app.enable_ai_discovery("/llms.txt")
```

This registers:

- `POST /agents/support` — runs the agent and returns JSON
- `POST /agents/support/stream` — streams `AgentEvent` frames over SSE
- `GET /llms.txt` — markdown summary of HTTP routes and MCP capabilities

## MCP client setup guide

### Claude Desktop

Add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "slowfw": {
      "command": "python",
      "args": ["-m", "slowfw", "mcp", "serve", "main:app"],
      "env": {}
    }
  }
}
```

### Cursor

In `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "slowfw": {
      "command": "python",
      "args": ["-m", "slowfw", "mcp", "serve", "main:app"]
    }
  }
}
```

### VS Code (GitHub Copilot)

In `.vscode/mcp.json`:

```json
{
  "servers": {
    "slowfw": {
      "type": "stdio",
      "command": "python",
      "args": ["-m", "slowfw", "mcp", "serve", "main:app"]
    }
  }
}
```

### MCP Inspector

Run `npx @modelcontextprotocol/inspector` and connect to your server via STDIO
or Streamable HTTP endpoint (`http://localhost:8000/mcp`).

### Streamable HTTP

For remote servers, use the Streamable HTTP transport:

```json
{
  "mcpServers": {
    "slowfw": {
      "url": "http://localhost:8000/mcp"
    }
  }
}
```

### Troubleshooting

- **stderr logging**: MCP servers log to stderr; stdout is reserved for JSON-RPC.
- **Allowed origins**: Configure CORS origins when using Streamable HTTP with
  browser-based clients.
- **Tool discovery**: Verify with `tools/list` JSON-RPC call after initialization.
