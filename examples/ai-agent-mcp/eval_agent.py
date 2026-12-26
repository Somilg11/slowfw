"""Offline fixture for slowfw eval eval_agent:make_agent cases.jsonl."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from slowfw import Agent, LLMResponse, Message, MockLLMProvider, ToolCall


@dataclass
class TicketStatus:
    ticket_id: str
    status: str


def lookup_ticket(ticket_id: str) -> TicketStatus:
    return TicketStatus(ticket_id, {"T-101": "open", "T-102": "resolved"}.get(ticket_id, "unknown"))


def respond(messages: list[Message], tools: list[dict[str, Any]]) -> LLMResponse | str:
    last = messages[-1]
    if last.role == "tool":
        return last.content
    if not last.content.startswith("T-"):
        return '{"ticket_id": "", "status": "missing ID"}'
    call = ToolCall(id="1", name="lookup_ticket", arguments={"ticket_id": last.content})
    return LLMResponse(content="", tool_calls=[call])


def make_agent() -> Agent:
    return Agent(
        provider=MockLLMProvider(handler=respond),
        tools=[lookup_ticket],
        output_type=TicketStatus,
    )
