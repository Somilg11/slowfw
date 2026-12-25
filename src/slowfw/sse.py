"""First-class Server-Sent Events (SSE) for streaming AI tokens, agents, and MCP.

Works identically on WSGI and ASGI with both synchronous and asynchronous
generators: a sync generator stays on the loop-free WSGI path, and an async
generator streams seamlessly on both protocols.

::

    from slowfw.sse import EventSourceResponse, SSEEvent

    @app.get("/stream")
    async def stream():
        async def events():
            yield SSEEvent(data={"token": "Hello"}, event="token", id="1")
            yield {"token": " world"}
        return EventSourceResponse(events())
"""

from __future__ import annotations

import json
import typing as t
from dataclasses import dataclass

from .response import Response, _default_json

__all__ = ["EventSourceResponse", "SSEEvent", "format_sse", "parse_sse_lines"]

SSEItem = t.Union["SSEEvent", bytes, str, dict[str, t.Any], list[t.Any], t.Any]


@dataclass(slots=True)
class SSEEvent:
    """One Server-Sent Event frame."""

    data: t.Any = None
    event: str | None = None
    id: str | None = None
    retry: int | None = None
    comment: str | None = None

    def encode(self) -> bytes:
        """Serialise this event to RFC/WHATWG wire format (UTF-8 bytes)."""
        lines: list[str] = []
        if self.comment is not None:
            for comment_line in str(self.comment).splitlines() or [""]:
                lines.append(f": {comment_line}")
        if self.id is not None:
            safe_id = str(self.id).replace("\r", "").replace("\n", "")
            lines.append(f"id: {safe_id}")
        if self.event is not None:
            safe_event = str(self.event).replace("\r", "").replace("\n", "")
            lines.append(f"event: {safe_event}")
        if self.retry is not None:
            lines.append(f"retry: {int(self.retry)}")
        if self.data is not None:
            if isinstance(self.data, bytes):
                payload = self.data.decode("utf-8", errors="replace")
            elif isinstance(self.data, str):
                payload = self.data
            else:
                payload = json.dumps(
                    self.data, default=_default_json, ensure_ascii=False, separators=(",", ":")
                )
            for data_line in payload.splitlines() or [""]:
                lines.append(f"data: {data_line}")
        if not lines:
            return b": keepalive\n\n"
        return ("\n".join(lines) + "\n\n").encode("utf-8")


def format_sse(item: SSEItem) -> bytes:
    """Normalise an event, dict, dataclass, string, or bytes into an SSE frame."""
    if isinstance(item, SSEEvent):
        return item.encode()
    if isinstance(item, bytes):
        if item.endswith(b"\n\n"):
            return item
        return SSEEvent(data=item).encode()
    return SSEEvent(data=item).encode()


def _encode_sync(source: t.Iterable[SSEItem]) -> t.Iterator[bytes]:
    for item in source:
        yield format_sse(item)


async def _encode_async(source: t.AsyncIterable[SSEItem]) -> t.AsyncIterator[bytes]:
    async for item in source:
        yield format_sse(item)


class EventSourceResponse(Response):
    """Stream Server-Sent Events over either WSGI or ASGI.

    Sets the standard streaming headers (including ``X-Accel-Buffering: no`` so
    nginx does not buffer LLM token streams).
    """

    media_type = "text/event-stream"

    def __init__(
        self,
        source: t.Iterable[SSEItem] | t.AsyncIterable[SSEItem],
        *,
        status_code: int = 200,
        headers: t.Mapping[str, str] | None = None,
        retry: int | None = None,
    ) -> None:
        merged = {
            "cache-control": "no-cache, no-transform",
            "connection": "keep-alive",
            "x-accel-buffering": "no",
        }
        if headers:
            for k, v in headers.items():
                merged[k.lower()] = v
        super().__init__(
            None, status_code=status_code, headers=merged, media_type="text/event-stream"
        )
        encoded: t.Iterable[bytes] | t.AsyncIterable[bytes]
        if hasattr(source, "__aiter__"):
            async_source = t.cast("t.AsyncIterable[SSEItem]", source)

            async def _async_stream() -> t.AsyncIterator[bytes]:
                if retry is not None:
                    yield SSEEvent(retry=retry).encode()
                async for chunk in _encode_async(async_source):
                    yield chunk

            encoded = _async_stream()
        else:
            sync_source = source

            def _sync_stream() -> t.Iterator[bytes]:
                if retry is not None:
                    yield SSEEvent(retry=retry).encode()
                yield from _encode_sync(sync_source)

            encoded = _sync_stream()
        self.stream(encoded, media_type="text/event-stream")


def parse_sse_lines(lines: t.Iterable[str | bytes]) -> t.Iterator[SSEEvent]:
    """Parse an SSE line stream into :class:`SSEEvent` frames.

    Useful both for testing SSE endpoints and for consuming streaming LLM APIs
    with zero external dependencies.
    """
    event_name: str | None = None
    event_id: str | None = None
    retry: int | None = None
    data_lines: list[str] = []
    comments: list[str] = []

    def flush() -> SSEEvent | None:
        nonlocal event_name, event_id, retry, data_lines, comments
        if not data_lines and event_name is None and not comments and retry is None:
            return None
        ev = SSEEvent(
            data="\n".join(data_lines) if data_lines else None,
            event=event_name,
            id=event_id,
            retry=retry,
            comment="\n".join(comments) if comments else None,
        )
        event_name = None
        retry = None
        data_lines = []
        comments = []
        return ev

    for raw in lines:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        line = line.rstrip("\r\n")
        if line == "":
            ev = flush()
            if ev is not None:
                yield ev
            continue
        if line.startswith(":"):
            comments.append(line[1:].lstrip(" "))
            continue
        field, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field == "data":
            data_lines.append(value)
        elif field == "event":
            event_name = value
        elif field == "id" and "\x00" not in value:
            event_id = value
        elif field == "retry":
            try:
                retry = int(value)
            except ValueError:
                pass

    trailing = flush()
    if trailing is not None:
        yield trailing
