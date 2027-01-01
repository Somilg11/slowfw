"""Zero-dependency Model Context Protocol (MCP) server for SlowAPI.

Supports both **Streamable HTTP** (mounted onto any :class:`~slowfw.app.SlowAPI`
app, working on both WSGI and ASGI) and **STDIO** (for desktop clients and
CLI-launched MCP servers).

::

    from slowfw import SlowAPI
    from slowfw.mcp import MCPServer

    app = SlowAPI(title="Inventory AI")
    mcp = MCPServer(name="inventory", version="1.0.0")

    @mcp.tool()
    def lookup_sku(sku: str) -> dict:
        \"\"\"Look up stock count for a SKU.\"\"\"
        return {"sku": sku, "in_stock": 42}

    @mcp.resource("sku://{sku}")
    def sku_resource(sku: str) -> str:
        return f"SKU {sku}: 42 units"

    @mcp.prompt()
    def restock_email(sku: str, quantity: int = 100) -> str:
        return f"Draft a supplier purchase order for {quantity} units of {sku}."

    app.mount_mcp(mcp, path="/mcp")
"""

from __future__ import annotations

import base64
import copy
import inspect
import json
import re
import sys
import threading
import time
import typing as t
import uuid
from dataclasses import dataclass, field

from ..ai.schema import FunctionSchema, coerce_tool_args, schema_from_callable
from ..ai.tools import Tool, ToolAnnotations, ToolRegistry
from ..concurrency import is_async_callable, run_coroutine_sync, run_in_threadpool
from ..di import Container
from ..exceptions import ConfigurationError, ValidationError
from ..request import Request
from ..response import Response, _default_json
from ..sse import EventSourceResponse, SSEEvent

if t.TYPE_CHECKING:  # pragma: no cover
    from ..app import SlowAPI

__all__ = [
    "SUPPORTED_PROTOCOL_VERSIONS",
    "MCPPrompt",
    "MCPResource",
    "MCPServer",
    "generate_llms_txt",
]

#: Supported MCP protocol revisions, newest first.
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]

_TEMPLATE_PARAM_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")

# JSON-RPC 2.0 standard error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
RESOURCE_NOT_FOUND = -32002

_LOG_LEVELS = ("debug", "info", "notice", "warning", "error", "critical", "alert", "emergency")


@dataclass
class MCPResource:
    """A static MCP resource or RFC 6570-style URI template resource."""

    uri: str
    handler: t.Callable[..., t.Any]
    name: str
    description: str = ""
    mime_type: str = "text/plain"
    is_template: bool = False
    _pattern: re.Pattern[str] | None = field(default=None, repr=False)
    is_async: bool = False

    def __post_init__(self) -> None:
        self.is_async = is_async_callable(self.handler)
        if "{" in self.uri and "}" in self.uri:
            self.is_template = True
            regex_parts: list[str] = []
            cursor = 0
            for match in _TEMPLATE_PARAM_RE.finditer(self.uri):
                regex_parts.append(re.escape(self.uri[cursor : match.start()]))
                regex_parts.append(f"(?P<{match.group(1)}>[^/]+)")
                cursor = match.end()
            regex_parts.append(re.escape(self.uri[cursor:]))
            self._pattern = re.compile("^" + "".join(regex_parts) + "$")

    def match(self, uri: str) -> dict[str, str] | None:
        if not self.is_template:
            return {} if uri == self.uri else None
        assert self._pattern is not None
        m = self._pattern.match(uri)
        return m.groupdict() if m else None

    def to_mcp_dict(self) -> dict[str, t.Any]:
        key = "uriTemplate" if self.is_template else "uri"
        payload: dict[str, t.Any] = {
            key: self.uri,
            "name": self.name,
            "mimeType": self.mime_type,
        }
        if self.description:
            payload["description"] = self.description
        return payload


@dataclass
class MCPPrompt:
    """A typed MCP prompt template compiled once at registration."""

    name: str
    handler: t.Callable[..., t.Any]
    description: str = ""
    schema: FunctionSchema = field(init=False)
    is_async: bool = field(init=False)

    def __post_init__(self) -> None:
        self.is_async = is_async_callable(self.handler)
        self.schema = schema_from_callable(
            self.handler,
            name=self.name,
            description=self.description,
            include_output_schema=False,
        )
        if not self.description:
            self.description = self.schema.description

    def to_mcp_dict(self) -> dict[str, t.Any]:
        args = [
            {
                "name": p.name,
                "required": p.required,
                **({"description": p.description} if p.description else {}),
            }
            for p in self.schema.parameters
        ]
        payload: dict[str, t.Any] = {"name": self.name}
        if self.description:
            payload["description"] = self.description
        if args:
            payload["arguments"] = args
        return payload


@dataclass
class _SessionState:
    session_id: str
    created_at: float
    protocol_version: str = DEFAULT_PROTOCOL_VERSION
    client_info: dict[str, t.Any] = field(default_factory=dict)
    log_level: str = "info"
    notification_cursor: int = 0


def _jsonrpc_result(req_id: t.Any, result: t.Any) -> dict[str, t.Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: t.Any, code: int, message: str, data: t.Any = None) -> dict[str, t.Any]:
    err: dict[str, t.Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class MCPServer:
    """Protocol-neutral Model Context Protocol server.

    Holds tools, resources, and prompts, handles JSON-RPC 2.0 dispatch, and
    exposes both Streamable HTTP (WSGI & ASGI) and STDIO transports.
    """

    def __init__(
        self,
        *,
        name: str = "slowfw-mcp",
        version: str = "0.1.0",
        instructions: str = "",
        tools: ToolRegistry | None = None,
        allowed_origins: t.Sequence[str] | None = None,
        require_session: bool = False,
        session_ttl: float = 3600.0,
    ) -> None:
        self.name = name
        self.version = version
        self.instructions = instructions
        self.tools = tools if tools is not None else ToolRegistry()
        self.resources: list[MCPResource] = []
        self.prompts: dict[str, MCPPrompt] = {}
        #: Optional Origin allow-list for DNS-rebinding protection on HTTP.
        self.allowed_origins = set(allowed_origins) if allowed_origins is not None else None
        self.require_session = require_session
        self.session_ttl = session_ttl
        self._sessions: dict[str, _SessionState] = {}
        self._lock = threading.Lock()
        self._app: SlowAPI | None = None
        #: Pending server-to-client notifications as ``(sequence, payload)``.
        self._notifications: list[tuple[int, dict[str, t.Any]]] = []
        self._notification_seq = 0
        # Cursor for consumers without a session (e.g. stdio).
        self._anonymous_cursor = 0
        self._notification_lock = threading.Lock()
        # Set once the server starts serving requests; registrations made
        # before that are part of the initial listing and need no event.
        self._serving = False

    # ------------------------------------------------------------ decorators

    def tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        tags: t.Sequence[str] = (),
        timeout: float | None = None,
        require_approval: bool = False,
        annotations: ToolAnnotations | None = None,
    ) -> t.Callable[[t.Callable[..., t.Any]], t.Callable[..., t.Any]]:
        """Register a function as an MCP tool."""
        tokens = list(self._app.container._providers) if self._app is not None else ()

        def decorator(fn: t.Callable[..., t.Any]) -> t.Callable[..., t.Any]:
            with self._lock:
                self.tools.register(
                    fn,
                    name=name,
                    description=description,
                    tags=tags,
                    timeout=timeout,
                    require_approval=require_approval,
                    annotations=annotations,
                    container_tokens=tokens,
                )
                mounted = self._app is not None and self._serving
            if mounted:
                self.notify("notifications/tools/list_changed")
            return fn

        return decorator

    def register_tool(self, item: Tool | t.Callable[..., t.Any], **kwargs: t.Any) -> Tool:
        tokens = list(self._app.container._providers) if self._app is not None else ()
        with self._lock:
            registered = self.tools.register(item, container_tokens=tokens, **kwargs)
            mounted = self._app is not None and self._serving
        if mounted:
            self.notify("notifications/tools/list_changed")
        return registered

    def resource(
        self,
        uri: str,
        *,
        name: str | None = None,
        description: str | None = None,
        mime_type: str = "text/plain",
    ) -> t.Callable[[t.Callable[..., t.Any]], t.Callable[..., t.Any]]:
        """Register a static resource or URI template (e.g. ``users://{id}``)."""

        def decorator(fn: t.Callable[..., t.Any]) -> t.Callable[..., t.Any]:
            doc = description if description is not None else (inspect.getdoc(fn) or "")
            res = MCPResource(
                uri=uri,
                handler=fn,
                name=name or fn.__name__,
                description=doc,
                mime_type=mime_type,
            )
            with self._lock:
                if any(existing.uri == uri for existing in self.resources):
                    raise ConfigurationError(f"Duplicate MCP resource URI {uri!r}.")
                self.resources.append(res)
                mounted = self._app is not None and self._serving
            if mounted:
                self.notify("notifications/resources/list_changed")
            return fn

        return decorator

    def prompt(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> t.Callable[[t.Callable[..., t.Any]], t.Callable[..., t.Any]]:
        """Register a typed MCP prompt template."""

        def decorator(fn: t.Callable[..., t.Any]) -> t.Callable[..., t.Any]:
            final_name = name or fn.__name__
            with self._lock:
                if final_name in self.prompts:
                    raise ConfigurationError(f"Duplicate MCP prompt name {final_name!r}.")
                doc = description if description is not None else (inspect.getdoc(fn) or "")
                self.prompts[final_name] = MCPPrompt(name=final_name, handler=fn, description=doc)
                mounted = self._app is not None and self._serving
            if mounted:
                self.notify("notifications/prompts/list_changed")
            return fn

        return decorator

    def recompile(self, container: Container) -> None:
        """Re-analyse tool schemas against the final application container."""
        tokens = list(container._providers)
        for registered in self.tools:
            registered.recompile(tokens)

    def notify(self, method: str, params: dict[str, t.Any] | None = None) -> None:
        """Queue a server-to-client notification."""
        msg: dict[str, t.Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = copy.deepcopy(params)
        with self._notification_lock:
            self._notification_seq += 1
            self._notifications.append((self._notification_seq, msg))
            # Bound the log so a long-running server cannot grow it without limit.
            if len(self._notifications) > 256:
                del self._notifications[: len(self._notifications) - 256]

    def drain_notifications(self, session_id: str | None = None) -> list[dict[str, t.Any]]:
        """Return pending notifications for a client.

        When ``session_id`` is given, only notifications queued since that
        session's last drain are returned, so each connected client receives
        every notification instead of the first consumer clearing the queue.
        Without a session, a single shared cursor is used (stdio transport).
        """
        state = self._get_session(session_id) if session_id else None
        with self._notification_lock:
            log = list(self._notifications)
            latest = self._notification_seq
            if state is not None:
                cursor = state.notification_cursor
                state.notification_cursor = latest
            else:
                cursor = self._anonymous_cursor
                self._anonymous_cursor = latest
        return [copy.deepcopy(msg) for seq, msg in log if seq > cursor]

    # ------------------------------------------------------------ sessions

    def _create_session(
        self, protocol_version: str, client_info: dict[str, t.Any]
    ) -> _SessionState:
        now = time.monotonic()
        with self._lock:
            self._prune_sessions(now)
            sid = uuid.uuid4().hex
            state = _SessionState(
                session_id=sid,
                created_at=now,
                protocol_version=protocol_version,
                client_info=client_info,
            )
            self._sessions[sid] = state
            return state

    def _get_session(self, session_id: str | None) -> _SessionState | None:
        if not session_id:
            return None
        with self._lock:
            self._prune_sessions(time.monotonic())
            return self._sessions.get(session_id)

    def _delete_session(self, session_id: str | None) -> bool:
        if not session_id:
            return False
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def _prune_sessions(self, now: float) -> None:
        if self.session_ttl <= 0:
            return
        expired = [
            sid for sid, st in self._sessions.items() if now - st.created_at > self.session_ttl
        ]
        for sid in expired:
            del self._sessions[sid]

    # ---------------------------------------------------------- JSON-RPC core

    def capabilities(self) -> dict[str, t.Any]:
        # Advertise list_changed for all three lists up front: tools,
        # resources, and prompts can be registered after initialize, and
        # clients only honour list_changed notifications they negotiated.
        return {
            "logging": {},
            "tools": {"listChanged": True},
            "resources": {"subscribe": False, "listChanged": True},
            "prompts": {"listChanged": True},
        }

    def server_info(self) -> dict[str, t.Any]:
        return {"name": self.name, "version": self.version}

    async def handle_message(
        self,
        payload: t.Any,
        *,
        container: Container | None = None,
        context: t.Any = None,
        session_id: str | None = None,
    ) -> tuple[dict[str, t.Any] | list[dict[str, t.Any]] | None, str | None]:
        """Dispatch a JSON-RPC 2.0 single or batch message.

        Returns ``(response_payload_or_none, new_session_id_or_none)``.
        Notifications produce ``None``.
        """
        if isinstance(payload, list):
            if not payload:
                return _jsonrpc_error(None, INVALID_REQUEST, "Batch request cannot be empty"), None
            responses: list[dict[str, t.Any]] = []
            created_sid: str | None = None
            for item in payload:
                resp, sid = await self._handle_single(
                    item, container=container, context=context, session_id=session_id
                )
                if sid:
                    created_sid = sid
                if resp is not None:
                    responses.append(resp)
            return (responses if responses else None), created_sid

        return await self._handle_single(
            payload, container=container, context=context, session_id=session_id
        )

    async def _handle_single(
        self,
        message: t.Any,
        *,
        container: Container | None,
        context: t.Any,
        session_id: str | None,
    ) -> tuple[dict[str, t.Any] | None, str | None]:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _jsonrpc_error(None, INVALID_REQUEST, "Invalid JSON-RPC 2.0 request"), None

        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(
                message.get("id"), INVALID_REQUEST, "Missing or invalid 'method'"
            ), None

        is_notification = "id" not in message
        req_id = message.get("id")
        params = message.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            if is_notification:
                return None, None
            return _jsonrpc_error(req_id, INVALID_PARAMS, "'params' must be an object"), None

        # Notifications require no response.
        if is_notification or method.startswith("notifications/"):
            return None, None

        try:
            if method == "initialize":
                requested = str(params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION)
                negotiated = (
                    requested
                    if requested in SUPPORTED_PROTOCOL_VERSIONS
                    else DEFAULT_PROTOCOL_VERSION
                )
                raw_client_info = params.get("clientInfo")
                client_info: dict[str, t.Any] = (
                    raw_client_info if isinstance(raw_client_info, dict) else {}
                )
                session = self._create_session(negotiated, client_info)
                result: dict[str, t.Any] = {
                    "protocolVersion": negotiated,
                    "capabilities": self.capabilities(),
                    "serverInfo": self.server_info(),
                }
                if self.instructions:
                    result["instructions"] = self.instructions
                return _jsonrpc_result(req_id, result), session.session_id

            if method == "ping":
                return _jsonrpc_result(req_id, {}), None

            if method == "logging/setLevel":
                level = str(params.get("level", "")).lower()
                if level not in _LOG_LEVELS:
                    return _jsonrpc_error(
                        req_id,
                        INVALID_PARAMS,
                        f"Invalid log level {level!r}. Expected one of {list(_LOG_LEVELS)}.",
                    ), None
                st = self._get_session(session_id)
                if st is not None:
                    st.log_level = level
                return _jsonrpc_result(req_id, {}), None

            if method == "tools/list":
                return _jsonrpc_result(req_id, {"tools": self.tools.to_mcp_schemas()}), None

            if method == "tools/call":
                tool_name = params.get("name")
                if not isinstance(tool_name, str) or not tool_name:
                    return _jsonrpc_error(
                        req_id, INVALID_PARAMS, "tools/call requires string 'name'"
                    ), None
                registered = self.tools.get(tool_name)
                if registered is None:
                    return _jsonrpc_error(
                        req_id,
                        METHOD_NOT_FOUND,
                        f"Unknown tool {tool_name!r}",
                    ), None
                arguments = params.get("arguments") or {}
                if not isinstance(arguments, dict):
                    return _jsonrpc_error(
                        req_id, INVALID_PARAMS, "'arguments' must be an object"
                    ), None
                tool_result = await registered.invoke(
                    arguments, container=container, context=context
                )
                return _jsonrpc_result(req_id, tool_result.to_mcp_dict()), None

            if method == "resources/list":
                static_resources = [r.to_mcp_dict() for r in self.resources if not r.is_template]
                return _jsonrpc_result(req_id, {"resources": static_resources}), None

            if method == "resources/templates/list":
                templates = [r.to_mcp_dict() for r in self.resources if r.is_template]
                return _jsonrpc_result(req_id, {"resourceTemplates": templates}), None

            if method == "resources/read":
                uri = params.get("uri")
                if not isinstance(uri, str) or not uri:
                    return _jsonrpc_error(
                        req_id, INVALID_PARAMS, "resources/read requires string 'uri'"
                    ), None
                contents = await self._read_resource(uri)
                if contents is None:
                    return _jsonrpc_error(
                        req_id, RESOURCE_NOT_FOUND, f"Resource not found: {uri!r}"
                    ), None
                return _jsonrpc_result(req_id, {"contents": contents}), None

            if method == "prompts/list":
                return _jsonrpc_result(
                    req_id, {"prompts": [p.to_mcp_dict() for p in self.prompts.values()]}
                ), None

            if method == "prompts/get":
                prompt_name = params.get("name")
                if not isinstance(prompt_name, str) or not prompt_name:
                    return _jsonrpc_error(
                        req_id, INVALID_PARAMS, "prompts/get requires string 'name'"
                    ), None
                prompt_obj = self.prompts.get(prompt_name)
                if prompt_obj is None:
                    return _jsonrpc_error(
                        req_id, METHOD_NOT_FOUND, f"Unknown prompt {prompt_name!r}"
                    ), None
                raw_args = params.get("arguments") or {}
                if not isinstance(raw_args, dict):
                    return _jsonrpc_error(
                        req_id, INVALID_PARAMS, "'arguments' must be an object"
                    ), None
                try:
                    coerced = coerce_tool_args(prompt_obj.schema, raw_args)
                except ValidationError as exc:
                    return _jsonrpc_error(
                        req_id, INVALID_PARAMS, "Invalid prompt arguments", exc.errors
                    ), None
                rendered = (
                    await prompt_obj.handler(**coerced)
                    if prompt_obj.is_async
                    else await run_in_threadpool(prompt_obj.handler, **coerced)
                )
                return _jsonrpc_result(
                    req_id, _format_prompt_result(rendered, prompt_obj.description)
                ), None

            return _jsonrpc_error(req_id, METHOD_NOT_FOUND, f"Method not found: {method!r}"), None
        except Exception as exc:
            return _jsonrpc_error(
                req_id,
                INTERNAL_ERROR,
                f"Internal error: {type(exc).__name__}",
            ), None

    async def _read_resource(self, uri: str) -> list[dict[str, t.Any]] | None:
        for resource in self.resources:
            matched = resource.match(uri)
            if matched is None:
                continue
            if resource.is_async:
                value = await resource.handler(**matched)
            else:
                value = await run_in_threadpool(resource.handler, **matched)
            if isinstance(value, bytes):
                return [
                    {
                        "uri": uri,
                        "mimeType": resource.mime_type,
                        "blob": base64.b64encode(value).decode("ascii"),
                    }
                ]
            if isinstance(value, str):
                return [{"uri": uri, "mimeType": resource.mime_type, "text": value}]
            if isinstance(value, dict) and ("text" in value or "blob" in value):
                return [{"uri": uri, "mimeType": resource.mime_type, **value}]
            return [
                {
                    "uri": uri,
                    "mimeType": "application/json"
                    if resource.mime_type == "text/plain"
                    else resource.mime_type,
                    "text": json.dumps(value, default=_default_json, ensure_ascii=False),
                }
            ]
        return None

    # --------------------------------------------------------- HTTP transport

    def _origin_ok(self, request: Request) -> bool:
        if self.allowed_origins is None:
            return True
        origin = request.get("origin")
        if origin is None:
            return True  # non-browser MCP clients omit Origin
        return "*" in self.allowed_origins or origin in self.allowed_origins

    def mount(
        self,
        app: SlowAPI,
        path: str = "/mcp",
        *,
        middlewares: t.Sequence[t.Any] = (),
        include_in_schema: bool = False,
        expose_manifest: bool = True,
    ) -> MCPServer:
        """Mount Streamable HTTP MCP endpoints onto ``app`` (WSGI and ASGI)."""
        self._app = app
        self.recompile(app.container)
        # Registrations made during setup are already reflected in the initial
        # listing, so do not queue list_changed notifications for them.
        with self._notification_lock:
            self._notifications.clear()
            self._anonymous_cursor = self._notification_seq
        endpoint = "/" + path.strip("/") if path.strip("/") else "/mcp"
        mcp = self

        async def mcp_post(req: Request, res: Response) -> Response:
            mcp._serving = True
            if not mcp._origin_ok(req):
                return res.status(403).json(
                    _jsonrpc_error(None, INVALID_REQUEST, "Origin not allowed")
                )
            try:
                raw_body = await req.body()
                payload = json.loads(raw_body.decode(req.charset or "utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return res.status(400).json(
                    _jsonrpc_error(None, PARSE_ERROR, "Parse error: invalid JSON")
                )

            sid = req.get("mcp-session-id")
            is_init = (isinstance(payload, dict) and payload.get("method") == "initialize") or (
                isinstance(payload, list)
                and any(isinstance(m, dict) and m.get("method") == "initialize" for m in payload)
            )
            if mcp.require_session and not is_init and mcp._get_session(sid) is None:
                return res.status(404).json(
                    _jsonrpc_error(None, INVALID_REQUEST, "Missing or expired Mcp-Session-Id")
                )

            container = req.scope.get("container")
            reply, new_sid = await mcp.handle_message(
                payload,
                container=container,
                context=None,
                session_id=sid,
            )
            if new_sid:
                res.set("Mcp-Session-Id", new_sid)
            if reply is None:
                return res.status(202).end()

            accept = (req.get("accept") or "").lower()
            wants_sse = "text/event-stream" in accept and "application/json" not in accept
            if wants_sse:
                headers = {"mcp-session-id": new_sid} if new_sid else {}
                events = [
                    SSEEvent(event="message", data=msg)
                    for msg in mcp.drain_notifications(new_sid or sid)
                ]
                events.append(SSEEvent(event="message", data=reply))
                return EventSourceResponse(events, headers=headers)
            return res.json(reply, 200)

        async def mcp_get(req: Request, res: Response) -> Response:
            mcp._serving = True
            if not mcp._origin_ok(req):
                return res.status(403).text("Origin not allowed")
            headers = {"mcp-session-id": req.get("mcp-session-id") or ""}
            if not headers["mcp-session-id"]:
                headers.clear()

            async def notify_stream() -> t.AsyncIterator[SSEEvent]:
                yield SSEEvent(
                    event="endpoint",
                    data={
                        "server": mcp.name,
                        "version": mcp.version,
                        "protocolVersion": DEFAULT_PROTOCOL_VERSION,
                    },
                )
                for msg in mcp.drain_notifications(req.get("mcp-session-id")):
                    yield SSEEvent(event="message", data=msg)

            return EventSourceResponse(notify_stream(), headers=headers)

        async def mcp_delete(req: Request, res: Response) -> Response:
            if not mcp._origin_ok(req):
                return res.status(403).text("Origin not allowed")
            sid = req.get("mcp-session-id")
            mcp._delete_session(sid)
            return res.status(204).end()

        app.add_route(
            endpoint,
            mcp_post,
            ["POST"],
            name=f"mcp:{self.name}:post",
            middlewares=middlewares,
            include_in_schema=include_in_schema,
            tags=("mcp",),
        )
        app.add_route(
            endpoint,
            mcp_get,
            ["GET"],
            name=f"mcp:{self.name}:get",
            middlewares=middlewares,
            include_in_schema=include_in_schema,
            tags=("mcp",),
        )
        app.add_route(
            endpoint,
            mcp_delete,
            ["DELETE"],
            name=f"mcp:{self.name}:delete",
            middlewares=middlewares,
            include_in_schema=include_in_schema,
            tags=("mcp",),
        )

        if expose_manifest:

            def mcp_manifest(res: Response) -> Response:
                return res.json(
                    {
                        "name": mcp.name,
                        "version": mcp.version,
                        "endpoint": endpoint,
                        "transport": "streamable-http",
                        "protocolVersions": list(SUPPORTED_PROTOCOL_VERSIONS),
                        "capabilities": mcp.capabilities(),
                        "tools": mcp.tools.to_mcp_schemas(),
                        "resources": [r.to_mcp_dict() for r in mcp.resources if not r.is_template],
                        "resourceTemplates": [
                            r.to_mcp_dict() for r in mcp.resources if r.is_template
                        ],
                        "prompts": [p.to_mcp_dict() for p in mcp.prompts.values()],
                    }
                )

            app.add_route(
                "/.well-known/mcp.json",
                mcp_manifest,
                ["GET"],
                name=f"mcp:{self.name}:manifest",
                include_in_schema=False,
            )

        return self

    # -------------------------------------------------------- STDIO transport

    def run_stdio(
        self,
        *,
        stdin: t.TextIO | None = None,
        stdout: t.TextIO | None = None,
    ) -> None:
        """Run this MCP server over newline-delimited JSON-RPC on stdin/stdout.

        All framework logging is routed to ``stderr`` so ``stdout`` remains
        100% pure JSON-RPC frames.
        """
        from ..logging import configure_logging

        configure_logging("INFO", stream=sys.stderr)
        inp = stdin if stdin is not None else sys.stdin
        out = stdout if stdout is not None else sys.stdout
        self._serving = True

        for line in inp:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                err = _jsonrpc_error(None, PARSE_ERROR, "Parse error: invalid JSON")
                out.write(json.dumps(err, ensure_ascii=False) + "\n")
                out.flush()
                continue

            container = (
                self._app.container.create_request_scope() if self._app is not None else None
            )
            try:
                reply, _ = run_coroutine_sync(self.handle_message(payload, container=container))
            finally:
                if container is not None:
                    run_coroutine_sync(container.close())

            for notification in self.drain_notifications():
                out.write(
                    json.dumps(notification, default=_default_json, ensure_ascii=False) + "\n"
                )
                out.flush()
            if reply is not None:
                out.write(json.dumps(reply, default=_default_json, ensure_ascii=False) + "\n")
                out.flush()


def _format_prompt_result(rendered: t.Any, description: str) -> dict[str, t.Any]:
    if isinstance(rendered, dict) and "messages" in rendered:
        return {
            "description": rendered.get("description", description),
            "messages": rendered["messages"],
        }
    if isinstance(rendered, list):
        return {"description": description, "messages": rendered}
    return {
        "description": description,
        "messages": [
            {
                "role": "user",
                "content": {"type": "text", "text": str(rendered)},
            }
        ],
    }


def generate_llms_txt(app: SlowAPI, *, mcp: MCPServer | None = None, mcp_path: str = "/mcp") -> str:
    """Generate a concise ``/llms.txt`` markdown index for AI agents & crawlers."""
    lines = [
        f"# {app.title}",
        "",
    ]
    if app.description:
        lines.extend([app.description.strip(), ""])
    lines.extend(["## Endpoints", ""])
    if app.openapi_url:
        lines.append(f"- OpenAPI schema: `{app.openapi_url}`")
    for route in sorted(app.routes, key=lambda r: (r.path, r.method)):
        if not route.include_in_schema:
            continue
        summary = f" — {route.summary}" if route.summary else ""
        lines.append(f"- `{route.method} {route.path}`{summary}")

    if mcp is not None:
        lines.extend(["", "## MCP Server", ""])
        lines.append(f"- Streamable HTTP endpoint: `{mcp_path}`")
        lines.append("- Manifest: `/.well-known/mcp.json`")
        if len(mcp.tools) > 0:
            lines.extend(["", "### Tools", ""])
            for t_obj in mcp.tools:
                desc = f": {t_obj.description.splitlines()[0]}" if t_obj.description else ""
                lines.append(f"- `{t_obj.name}`{desc}")
        if mcp.resources:
            lines.extend(["", "### Resources", ""])
            for r_obj in mcp.resources:
                desc = f": {r_obj.description.splitlines()[0]}" if r_obj.description else ""
                lines.append(f"- `{r_obj.uri}` ({r_obj.mime_type}){desc}")
        if mcp.prompts:
            lines.extend(["", "### Prompts", ""])
            for p_obj in mcp.prompts.values():
                desc = f": {p_obj.description.splitlines()[0]}" if p_obj.description else ""
                lines.append(f"- `{p_obj.name}`{desc}")
    return "\n".join(lines) + "\n"
