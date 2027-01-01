"""ASGI adapter -- uvicorn, hypercorn, daphne, granian.

Implements the ``lifespan``, ``http`` and ``websocket`` scopes.  Sync handlers
reached through this adapter are offloaded to a worker thread by
:class:`~slowfw.middleware.base.AsyncExecutor`, so a blocking handler slows
itself down and nothing else.

WebSocket support is echo-only: connections are accepted on every path and
frames are echoed back.  It does not run the application's HTTP middleware
or route guards, so it is intended for development and simple echo endpoints;
production deployments that need authenticated WebSockets should front the
application with an authenticating proxy or implement a dedicated handler.
"""

from __future__ import annotations

import asyncio
import typing as t

from ..datastructures import MutableHeaders
from ..middleware.base import AsyncExecutor
from ..request import AsyncBodyReader, Request
from ..response import Response

if t.TYPE_CHECKING:  # pragma: no cover
    from ..app import SlowAPI

__all__ = ["ASGIAdapter"]

Receive = t.Callable[[], t.Awaitable[t.MutableMapping[str, t.Any]]]
Send = t.Callable[[t.MutableMapping[str, t.Any]], t.Awaitable[None]]


class ASGIAdapter:
    """Callable ASGI application wrapping a :class:`~slowfw.app.SlowAPI`."""

    def __init__(self, app: SlowAPI) -> None:
        self.app = app

    async def __call__(
        self, scope: t.MutableMapping[str, t.Any], receive: Receive, send: Send
    ) -> None:
        scope_type = scope["type"]
        if scope_type == "lifespan":
            await self._lifespan(receive, send)
        elif scope_type == "http":
            await self._http(scope, receive, send)
        elif scope_type == "websocket":
            await self._websocket(scope, receive, send)
        else:  # pragma: no cover - future scope types
            raise NotImplementedError(f"Unsupported ASGI scope type: {scope_type!r}")

    async def _lifespan(self, receive: Receive, send: Send) -> None:
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                try:
                    await self.app.startup()
                except Exception as exc:
                    await send({"type": "lifespan.startup.failed", "message": repr(exc)})
                    return
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                try:
                    await self.app.shutdown()
                except Exception as exc:
                    await send({"type": "lifespan.shutdown.failed", "message": repr(exc)})
                    return
                await send({"type": "lifespan.shutdown.complete"})
                return

    async def _http(
        self, scope: t.MutableMapping[str, t.Any], receive: Receive, send: Send
    ) -> None:
        if not self.app._started:
            # Some servers skip lifespan entirely (and test clients often do).
            await self.app.startup()

        loop = asyncio.get_running_loop()
        scope.setdefault("protocol", "asgi")
        request = Request(
            scope,
            AsyncBodyReader(receive, loop),
            app=self.app,
            max_body_size=self.app.max_body_size,
        )
        response = Response()

        result = await self.app.dispatch(request, response, AsyncExecutor(loop), loop)
        await self._write(result, request, send)

    async def _websocket(
        self, scope: t.MutableMapping[str, t.Any], receive: Receive, send: Send
    ) -> None:
        if not self.app._started:
            await self.app.startup()
        # The server sends a websocket.connect event before the handshake is
        # accepted; ASGI requires us to receive it before sending accept.
        try:
            first = await receive()
        except Exception:
            first = {"type": "websocket.disconnect"}
        if first.get("type") != "websocket.connect":
            await send({"type": "websocket.close", "code": 1011})
            return

        await send({"type": "websocket.accept"})
        max_frame = getattr(self.app, "max_body_size", 1_048_576)
        disconnected = False
        try:
            while True:
                message = await receive()
                message_type = message.get("type")
                if message_type == "websocket.disconnect":
                    # The peer is already gone; sending close after disconnect
                    # is a protocol error, so just stop.
                    disconnected = True
                    break
                if message_type != "websocket.receive":
                    continue
                text = message.get("text")
                data = message.get("bytes")
                if text is not None and len(text.encode("utf-8")) > max_frame:
                    await send({"type": "websocket.close", "code": 1009})
                    disconnected = True
                    break
                if data is not None and len(data) > max_frame:
                    await send({"type": "websocket.close", "code": 1009})
                    disconnected = True
                    break
                if text is not None:
                    await send({"type": "websocket.send", "text": text})
                elif data is not None:
                    await send({"type": "websocket.send", "bytes": data})
        except Exception:
            # Unexpected receive/send failure: report an abnormal closure
            # rather than suppressing it as a clean shutdown.
            try:
                await send({"type": "websocket.close", "code": 1011})
            except Exception:  # noqa: S110
                pass
            return
        if not disconnected:
            try:
                await send({"type": "websocket.close", "code": 1000})
            except Exception:  # noqa: S110
                pass

    async def _write(self, response: Response, request: Request, send: Send) -> None:
        headers = MutableHeaders(response.raw_headers()).encode()
        await send(
            {
                "type": "http.response.start",
                "status": response.status_code,
                "headers": headers,
            }
        )

        bodyless = request.method == "HEAD" or response.status_code in (204, 304)
        if bodyless:
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        elif not response.is_streaming:
            await send({"type": "http.response.body", "body": response.body, "more_body": False})
        else:
            async for chunk in response.iter_chunks():
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b"", "more_body": False})

        if response.background is not None:
            from ..concurrency import call_maybe_async

            await call_maybe_async(response.background)
