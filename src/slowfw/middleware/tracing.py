"""Opt-in request tracing middleware."""

from __future__ import annotations

import typing as t
import uuid

from ..decorators import never_suspends
from ..response import Response
from .base import Middleware


@never_suspends
class TracingMiddleware(Middleware):
    """Attach a trace id to each request and expose it via response header."""

    def __init__(self, *, header: str = "X-Trace-Id") -> None:
        self.header = header

    async def dispatch(
        self, request: t.Any, response: t.Any, call_next: t.Callable[[], t.Any]
    ) -> t.Any:
        state = getattr(request, "state", None)
        trace_id = state.get("trace_id") if state is not None else None
        if not isinstance(trace_id, str) or not trace_id:
            trace_id = uuid.uuid4().hex
        # Validate trace ID is Latin-1 encodable for HTTP headers.
        try:
            trace_id.encode("latin-1")
        except (UnicodeEncodeError, AttributeError):
            trace_id = uuid.uuid4().hex
        if state is not None:
            state.trace_id = trace_id
        result = None
        try:
            result = await call_next()
        finally:
            target = result if isinstance(result, Response) else response
            if isinstance(target, Response):
                target.set(self.header, trace_id)
        return result
