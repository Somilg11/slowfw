"""Opt-in request tracing middleware."""

from __future__ import annotations

import typing as t
import uuid

from .base import Middleware


class TracingMiddleware(Middleware):
    """Attach a trace id to each request and expose it via response header."""

    def __init__(self, *, header: str = "X-Trace-Id") -> None:
        self.header = header

    async def dispatch(self, request: t.Any, response: t.Any, call_next: t.Callable[[], t.Any]) -> t.Any:
        trace_id = getattr(request, "state", {}).get("trace_id") if hasattr(request, "state") else None
        if not trace_id:
            trace_id = uuid.uuid4().hex
        if hasattr(request, "state"):
            request.state.trace_id = trace_id
        response.set(self.header, trace_id)
        return await call_next()
