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

The [AI Agent + MCP example](https://github.com/Somilg11/slowfw/tree/master/examples/ai-agent-mcp)
is a self-contained demo with synthetic ticket data. It needs no API key or
external service. From the repository root, install the development
environment once:

```bash
make install
```

These shell commands use the Linux/macOS virtual environment path. On Windows,
run `py -m venv .venv` and
`.\.venv\Scripts\python.exe -m pip install -e ".[dev,all]"` from the
repository root, then use
`..\..\.venv\Scripts\python.exe` instead of `../../.venv/bin/python` below.

Then inspect the tool schema from the example directory:

```bash
cd examples/ai-agent-mcp
../../.venv/bin/python -m slowfw tools main:app --format mcp
```

The result includes a `lookup_ticket` tool with a required `ticket_id`
argument. Try `T-101` in a connected client; the example returns a fake ticket
with status `open`. This is test data, not a connection to a real ticket
system.

### Choose a transport

Use **STDIO** when the client launches the server as a local process. MCP
messages use the process's standard input and output. Use **Streamable HTTP**
when the server is already running and the client connects to its URL.

To run the example over HTTP, start this command from
`examples/ai-agent-mcp/` and leave it running:

```bash
../../.venv/bin/python -m slowfw mcp main:app \
  --transport http --host 127.0.0.1 --port 8000
```

In PowerShell, use the same executable path on one line:

```powershell
..\..\.venv\Scripts\python.exe -m slowfw mcp main:app --transport http --host 127.0.0.1 --port 8000
```

The MCP endpoint is `http://127.0.0.1:8000/mcp`. The server also exposes
`http://127.0.0.1:8000/.well-known/mcp.json` as discovery metadata.

### Configure clients

Client configuration formats change over time, so check the linked official
instructions for your installed version. Replace `/absolute/path/to/slowfw`
with the full path to your clone. These STDIO settings use `uv` to run the
project from the example directory; install `uv` if it is not already
available. If a desktop app cannot find `uv` on its `PATH`, set `command` to
the full path to the `uv` executable. In Windows configuration files, use
forward slashes in absolute paths (for example,
`C:/Users/you/slowfw/examples/ai-agent-mcp`).

**Claude Desktop** uses a `mcpServers` entry in its
[local server configuration](https://modelcontextprotocol.io/docs/develop/connect-local-servers):

```json
{
  "mcpServers": {
    "slowfw-demo": {
      "command": "uv",
      "args": [
        "run",
        "--project",
        "/absolute/path/to/slowfw",
        "--directory",
        "/absolute/path/to/slowfw/examples/ai-agent-mcp",
        "python",
        "-m",
        "slowfw",
        "mcp",
        "main:app",
        "--transport",
        "stdio"
      ]
    }
  }
}
```

This local-process configuration is for STDIO. If your Claude Desktop version
offers remote MCP connectors, configure an HTTP server through that feature;
do not put a URL in the local `mcpServers` entry above.

**Cursor** uses the same `mcpServers` shape in its
[MCP settings](https://docs.cursor.com/context/mcp). This local-process
example uses STDIO. To connect Cursor to the HTTP server instead, configure
the endpoint URL:

```json
{
  "mcpServers": {
    "slowfw-http": {
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

**Visual Studio Code** uses a `servers` object in `.vscode/mcp.json`. For
STDIO, set the `type` to `stdio` and use the same `command` and `args` as the
Claude Desktop example. For HTTP, use:

```json
{
  "servers": {
    "slowfw-http": {
      "type": "http",
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

See the [VS Code MCP server guide](https://code.visualstudio.com/docs/copilot/chat/mcp-servers)
for the current configuration location and client requirements.

**MCP Inspector** can connect using either transport. Start the
[Inspector](https://github.com/modelcontextprotocol/inspector) with:

```bash
npx -y @modelcontextprotocol/inspector
```

In the Inspector, choose STDIO and enter the `uv` command and arguments from
the Claude Desktop example, or choose Streamable HTTP and enter
`http://127.0.0.1:8000/mcp`. Open the **Tools** view to see `lookup_ticket`,
then call it with `ticket_id` set to `T-101`.

### HTTP origin protection

For an explicitly configured server, `allowed_origins` restricts browser
requests to the listed `Origin` values and helps protect against DNS
rebinding. Browser clients also need CORS middleware to handle preflight
requests and let browser code read the MCP session header. Configure its
origin to match the MCP allow-list:

```python
from slowfw import MCPServer, SlowAPI
from slowfw.middleware import CORSMiddleware

app = SlowAPI()
app.use(
    CORSMiddleware(
        allow_origins=["https://app.example.com"],
        allow_headers=["Mcp-Protocol-Version", "Mcp-Session-Id"],
        expose_headers=["Mcp-Session-Id"],
    )
)

mcp = MCPServer(
    name="inventory",
    version="1.0.0",
    allowed_origins=["https://app.example.com"],
    require_session=True,
)

@mcp.tool()
def inventory_status() -> dict[str, str]:
    """Return a synthetic inventory status."""
    return {"status": "ok"}

app.mount_mcp(mcp, path="/mcp")
```

List the exact origins your browser-based client uses, including the scheme
and port when present. Requests without an `Origin` header are allowed for
non-browser clients. Avoid `"*"` on a publicly reachable server; this
allow-list is not authentication. `require_session=True` is a separate
session check and does not authenticate a user.

For browser clients using the MCP server-sent event stream (`GET /mcp`), verify
that the returned stream response includes the expected CORS headers,
including `Access-Control-Allow-Origin` and
`Access-Control-Expose-Headers: Mcp-Session-Id`. The current middleware does
not add these headers to a separately returned stream response; that
middleware limitation needs a separate runtime fix and is not changed by this
guide.

### STDIO logging

SlowFW redirects its own logs to `stderr` when running STDIO, keeping
`stdout` free for JSON-RPC messages. Do not add `print()` calls or other
diagnostic output to `stdout` in an MCP server; it would corrupt the protocol
stream. Check the MCP client's logs or terminal `stderr` output when
troubleshooting.

## Agentic Runtime

`Agent` provides a guardrailed, observable tool-calling loop with:

- `max_steps`, `max_tool_calls`, `max_tokens`, and `timeout_seconds`
- Duplicate tool-call loop detection (`detect_loops=True`)
- Human-in-the-loop approval hooks for `require_approval=True` tools
- Structured outputs (`output_type=MyDataclass`) with automatic retry feedback
- Session memory via `MemoryStore` / `InMemoryStore` / `SQLiteMemoryStore`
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

### SQLite memory store

`SQLiteMemoryStore` is a persistent `MemoryStore` that uses only the standard
library `sqlite3` module. Pass a file path to persist conversations across
restarts. The default `":memory:"` path does **not** persist across reopen.

```python
from slowfw.ai import Agent, SQLiteMemoryStore

memory = SQLiteMemoryStore("conversations.db", max_messages=100, max_sessions=10_000)
agent = Agent(provider=provider, memory=memory)

result = agent.run_sync("Remember my name is Ada.", session_id="user-1")

# Call close() before deleting the database file or when shutting down.
memory.close()
```

- Sessions are isolated by `session_id` and evicted oldest-first when
  `max_sessions` is exceeded.
- `max_messages` caps retained history. Trimming drops orphaned tool results
  and keeps a pending assistant tool call.
- Database files are created and kept with owner-only (`0600`) permissions.
- Use `generation(session_id)` and `save(..., expected_generation=gen)` for
  optimistic concurrency. A stale value raises `MemoryConflictError`.
- `Agent` uses `load_with_generation()` when it loads history (or `generation()`
  when you supply `history`), so concurrent turns on the same session raise
  `MemoryConflictError` instead of losing history.
