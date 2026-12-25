"""Typed tool definitions, registries, execution, and multi-provider schema export.

Tools share the exact same type annotations, DTOs, ``Annotated`` constraints,
and dependency injection container as HTTP handlers -- write a capability once
and expose it simultaneously to REST, agents, OpenAI/Anthropic/Gemini function
calling, and MCP servers.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
import typing as t
from dataclasses import dataclass, field

from ..concurrency import is_async_callable, maybe_await, run_in_threadpool
from ..di import Container
from ..exceptions import ConfigurationError, ValidationError
from ..response import _default_json
from .schema import FunctionSchema, coerce_tool_args, schema_from_callable

__all__ = ["Tool", "ToolAnnotations", "ToolRegistry", "ToolResult", "tool"]


@dataclass(slots=True)
class ToolAnnotations:
    """MCP-compatible behavioral hints for safety & approval policies."""

    title: str | None = None
    read_only_hint: bool | None = None
    destructive_hint: bool | None = None
    idempotent_hint: bool | None = None
    open_world_hint: bool | None = None

    def to_mcp_dict(self) -> dict[str, t.Any]:
        mapping = {
            "title": self.title,
            "readOnlyHint": self.read_only_hint,
            "destructiveHint": self.destructive_hint,
            "idempotentHint": self.idempotent_hint,
            "openWorldHint": self.open_world_hint,
        }
        return {k: v for k, v in mapping.items() if v is not None}


@dataclass
class ToolResult:
    """Structured result of invoking a tool."""

    content: t.Any
    is_error: bool = False
    structured_content: dict[str, t.Any] | None = None
    duration_ms: float = 0.0
    metadata: dict[str, t.Any] = field(default_factory=dict)

    def as_text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        return json.dumps(self.content, default=_default_json, ensure_ascii=False)

    def to_mcp_dict(self) -> dict[str, t.Any]:
        payload: dict[str, t.Any] = {
            "content": [{"type": "text", "text": self.as_text()}],
            "isError": self.is_error,
        }
        if self.structured_content is not None and not self.is_error:
            payload["structuredContent"] = self.structured_content
        return payload


class Tool:
    """A compiled, schema-backed callable usable by agents and MCP servers."""

    def __init__(
        self,
        func: t.Callable[..., t.Any],
        *,
        name: str | None = None,
        description: str | None = None,
        tags: t.Sequence[str] = (),
        timeout: float | None = None,
        require_approval: bool = False,
        annotations: ToolAnnotations | None = None,
        container_tokens: t.Collection[t.Any] = (),
    ) -> None:
        self.func = func
        self.tags = tuple(tags)
        self.timeout = timeout
        self.require_approval = require_approval
        self.annotations = annotations
        self.is_async = is_async_callable(func)
        self.schema: FunctionSchema = schema_from_callable(
            func,
            name=name,
            description=description,
            container_tokens=container_tokens,
        )
        self.name = self.schema.name
        self.description = self.schema.description

    def recompile(self, container_tokens: t.Collection[t.Any]) -> None:
        """Re-analyse injected parameters once the app container is finalised."""
        self.schema = schema_from_callable(
            self.func,
            name=self.name,
            description=self.description,
            container_tokens=container_tokens,
        )

    # --------------------------------------------------------- schema exports

    def to_mcp_schema(self) -> dict[str, t.Any]:
        entry: dict[str, t.Any] = {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.schema.input_schema,
        }
        if self.schema.output_schema is not None:
            entry["outputSchema"] = self.schema.output_schema
        if self.annotations is not None:
            hint_dict = self.annotations.to_mcp_dict()
            if hint_dict:
                entry["annotations"] = hint_dict
        return entry

    def to_openai_schema(self) -> dict[str, t.Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema.input_schema,
            },
        }

    def to_anthropic_schema(self) -> dict[str, t.Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.schema.input_schema,
        }

    def to_gemini_schema(self) -> dict[str, t.Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.schema.input_schema,
        }

    # ------------------------------------------------------------- execution

    def invoke_sync(
        self,
        arguments: t.Mapping[str, t.Any] | None = None,
        *,
        injected_values: t.Mapping[str, t.Any] | None = None,
    ) -> ToolResult:
        """Execute a synchronous tool inline, returning a :class:`ToolResult`."""
        started = time.perf_counter()
        try:
            kwargs = coerce_tool_args(self.schema, arguments)
            if injected_values:
                kwargs.update(injected_values)
            if self.is_async:
                from ..concurrency import run_coroutine_sync

                raw = run_coroutine_sync(self.func(**kwargs))
            else:
                raw = self.func(**kwargs)
            return self._wrap_result(raw, started)
        except ValidationError as exc:
            return ToolResult(
                content=f"Validation error for tool '{self.name}': {json.dumps(exc.errors)}",
                is_error=True,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except Exception as exc:
            return ToolResult(
                content=f"Error executing tool '{self.name}': {type(exc).__name__}: {exc}",
                is_error=True,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )

    async def invoke(
        self,
        arguments: t.Mapping[str, t.Any] | None = None,
        *,
        container: Container | None = None,
        context: t.Any = None,
    ) -> ToolResult:
        """Validate arguments, inject DI dependencies, and invoke the tool."""
        started = time.perf_counter()
        try:
            kwargs = coerce_tool_args(self.schema, arguments)
            for pname, (kind, token) in self.schema.injected.items():
                if kind == "context" and context is not None:
                    kwargs[pname] = context
                elif kind == "request" and context is not None:
                    kwargs[pname] = context.request
                elif kind == "response" and context is not None:
                    kwargs[pname] = context.response
                elif kind == "inject" and container is not None:
                    kwargs[pname] = await container.resolve(token)
                elif kind == "depends":
                    val = token()
                    if inspect.isasyncgen(val):
                        kwargs[pname] = await val.__anext__()
                        if container is not None:
                            container._teardowns.append(val)
                    elif inspect.isgenerator(val):
                        kwargs[pname] = next(val)
                        if container is not None:
                            container._teardowns.append(val)
                    else:
                        kwargs[pname] = await maybe_await(val)
                else:
                    raise ConfigurationError(
                        f"Tool '{self.name}' requires injected parameter '{pname}' ({kind}), "
                        "which is unavailable in this execution context."
                    )

            async def _call() -> t.Any:
                if self.is_async:
                    return await self.func(**kwargs)
                return await run_in_threadpool(self.func, **kwargs)

            if self.timeout is not None:
                raw = await asyncio.wait_for(_call(), timeout=self.timeout)
            else:
                raw = await _call()
            return self._wrap_result(raw, started)
        except (TimeoutError, asyncio.TimeoutError):
            return ToolResult(
                content=f"Tool '{self.name}' timed out after {self.timeout}s",
                is_error=True,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except ValidationError as exc:
            return ToolResult(
                content=f"Validation error for tool '{self.name}': {json.dumps(exc.errors)}",
                is_error=True,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except Exception as exc:
            return ToolResult(
                content=f"Error executing tool '{self.name}': {type(exc).__name__}: {exc}",
                is_error=True,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )

    def _wrap_result(self, raw: t.Any, started: float) -> ToolResult:
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        if isinstance(raw, ToolResult):
            raw.duration_ms = elapsed
            return raw
        structured: dict[str, t.Any] | None = None
        if isinstance(raw, dict):
            structured = raw
        elif hasattr(raw, "model_dump"):
            structured = raw.model_dump(mode="json")
        else:
            import dataclasses

            if dataclasses.is_dataclass(raw) and not isinstance(raw, type):
                structured = dataclasses.asdict(raw)
        return ToolResult(
            content=raw, is_error=False, structured_content=structured, duration_ms=elapsed
        )

    def __repr__(self) -> str:
        return f"<Tool {self.name!r}>"


def tool(
    _func: t.Callable[..., t.Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    tags: t.Sequence[str] = (),
    timeout: float | None = None,
    require_approval: bool = False,
    annotations: ToolAnnotations | None = None,
) -> t.Any:
    """Turn a function into a reusable :class:`Tool` object."""

    def wrap(fn: t.Callable[..., t.Any]) -> Tool:
        return Tool(
            fn,
            name=name,
            description=description,
            tags=tags,
            timeout=timeout,
            require_approval=require_approval,
            annotations=annotations,
        )

    return wrap if _func is None else wrap(_func)


class ToolRegistry:
    """Named collection of :class:`Tool` objects with multi-provider exports."""

    def __init__(self, tools: t.Iterable[Tool | t.Callable[..., t.Any]] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for item in tools:
            self.register(item)

    def register(
        self,
        item: Tool | t.Callable[..., t.Any],
        *,
        name: str | None = None,
        description: str | None = None,
        tags: t.Sequence[str] = (),
        timeout: float | None = None,
        require_approval: bool = False,
        annotations: ToolAnnotations | None = None,
        container_tokens: t.Collection[t.Any] = (),
    ) -> Tool:
        compiled = (
            item
            if isinstance(item, Tool)
            else Tool(
                item,
                name=name,
                description=description,
                tags=tags,
                timeout=timeout,
                require_approval=require_approval,
                annotations=annotations,
                container_tokens=container_tokens,
            )
        )
        if compiled.name in self._tools:
            raise ConfigurationError(
                f"Duplicate tool name {compiled.name!r}. Pass a unique name= to @tool(...)."
            )
        self._tools[compiled.name] = compiled
        return compiled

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
        """Decorator form of :meth:`register`."""

        def decorator(fn: t.Callable[..., t.Any]) -> t.Callable[..., t.Any]:
            self.register(
                fn,
                name=name,
                description=description,
                tags=tags,
                timeout=timeout,
                require_approval=require_approval,
                annotations=annotations,
            )
            return fn

        return decorator

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def to_mcp_schemas(self) -> list[dict[str, t.Any]]:
        return [t.to_mcp_schema() for t in self._tools.values()]

    def to_openai_schemas(self) -> list[dict[str, t.Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def to_anthropic_schemas(self) -> list[dict[str, t.Any]]:
        return [t.to_anthropic_schema() for t in self._tools.values()]

    def to_gemini_schemas(self) -> list[dict[str, t.Any]]:
        return [t.to_gemini_schema() for t in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self) -> t.Iterator[Tool]:
        return iter(self._tools.values())
