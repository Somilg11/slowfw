"""AI-first SlowAPI example: REST + tool-calling agent + native MCP server.

Run over HTTP (WSGI or ASGI):
    uvicorn main:app --reload
    gunicorn main:app --workers 2

Run as an MCP STDIO server:
    python -m slowfw mcp main:app --transport stdio

Inspect exported tool schemas:
    python -m slowfw tools main:app --format openai
    python -m slowfw tools main:app --format mcp
"""

from __future__ import annotations

from dataclasses import dataclass

from slowfw import (
    Agent,
    InMemoryStore,
    LLMResponse,
    MockLLMProvider,
    SlowAPI,
    ToolAnnotations,
    ToolCall,
    injectable,
)
from slowfw.middleware import AccessLogMiddleware, CORSMiddleware, SecurityHeadersMiddleware


@injectable()
class TicketStore:
    def __init__(self) -> None:
        self._tickets: dict[str, dict[str, str]] = {
            "T-101": {"id": "T-101", "status": "open", "summary": "SSO redirect loop"},
            "T-102": {"id": "T-102", "status": "resolved", "summary": "Invoice PDF timeout"},
        }

    def get(self, ticket_id: str) -> dict[str, str] | None:
        return self._tickets.get(ticket_id)


@dataclass
class SupportAnswer:
    ticket_id: str
    status: str
    recommendation: str


app = SlowAPI(
    title="Support AI Service",
    version="0.1.0",
    description="Dual-protocol API exposing REST, an agentic loop, and an MCP server.",
    providers=[TicketStore],
)
app.use(SecurityHeadersMiddleware(), AccessLogMiddleware(), CORSMiddleware(allow_origins=["*"]))


@app.get("/health", tags=["ops"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.tool(annotations=ToolAnnotations(title="Lookup Ticket", read_only_hint=True))
def lookup_ticket(ticket_id: str, store: TicketStore) -> dict[str, str]:
    """Fetch a support ticket by ID.

    :param ticket_id: Ticket identifier such as T-101.
    """
    ticket = store.get(ticket_id)
    if ticket is None:
        return {"error": f"Ticket {ticket_id} not found"}
    return ticket


@app.resource("tickets://{ticket_id}", mime_type="application/json")
def ticket_resource(ticket_id: str) -> dict[str, str]:
    """Expose ticket records as MCP resources."""
    return {"id": ticket_id, "url": f"/tickets/{ticket_id}"}


@app.prompt()
def triage_prompt(ticket_id: str, urgency: str = "normal") -> str:
    """Create a structured triage prompt for a support engineer."""
    return f"Triage ticket {ticket_id} with urgency={urgency} and propose next steps."


# Swap MockLLMProvider with OpenAICompatibleProvider(model="gpt-4o-mini") for live calls.
_demo_provider = MockLLMProvider(
    handler=lambda messages, _tools: (
        LLMResponse(
            content="",
            tool_calls=[
                ToolCall(id="call_1", name="lookup_ticket", arguments={"ticket_id": "T-101"})
            ],
        )
        if not any(m.role == "tool" for m in messages)
        else LLMResponse(
            content='{"ticket_id": "T-101", "status": "open", "recommendation": "Inspect IdP callback URI."}'
        )
    )
)

support_agent = Agent(
    name="support",
    provider=_demo_provider,
    instructions="You are a concise backend support triage agent.",
    tools=app._ensure_mcp().tools,
    memory=InMemoryStore(),
    output_type=SupportAnswer,
)
app.mount_agent(support_agent, path="/agents/support")
app.enable_ai_discovery("/llms.txt")
