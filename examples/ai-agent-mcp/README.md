# AI Agent + MCP Example

Demonstrates `slowfw` as an AI-first, zero-dependency, dual-protocol framework:

- **Typed MCP tools** with DI injection (`@app.tool()`)
- **MCP resource templates** (`@app.resource("tickets://{ticket_id}")`)
- **MCP prompt templates** (`@app.prompt()`)
- **Streamable HTTP** (`POST/GET/DELETE /mcp`) + **STDIO** transport
- **Agentic runtime** with structured output & SSE streaming (`/agents/support`, `/agents/support/stream`)
- **AI discovery** (`/llms.txt`, `/.well-known/mcp.json`)

## Run

```bash
python -m slowfw run main:app --reload
python -m slowfw tools main:app --format openai
python -m slowfw mcp main:app --transport stdio
```
