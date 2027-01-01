"""Observable, guardrailed agentic runtime for SlowAPI.

Supports:

* Tool-calling loops with ``max_steps``, ``max_tool_calls``, token budgets,
  timeouts, and duplicate-call loop detection.
* Structured outputs (dataclasses, ``TypedDict``, Pydantic) with automatic
  self-correction retries when the model returns invalid JSON.
* Human-in-the-loop approval hooks for tools marked ``require_approval=True``.
* Streaming :class:`AgentEvent` objects ready for :class:`EventSourceResponse`.
* Pluggable session :class:`MemoryStore` for multi-turn conversations.
* Multi-agent composition via :meth:`Agent.as_tool`.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import typing as t
import uuid
from dataclasses import dataclass, field

from ..concurrency import is_async_callable, maybe_await, run_coroutine_sync
from ..di import Container
from ..exceptions import SlowAPIError, ValidationError
from ..response import _default_json
from ..sse import EventSourceResponse, SSEEvent
from .providers import (
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    Message,
    TokenBudget,
    ToolCall,
    Usage,
)
from .schema import parse_structured_output
from .tools import Tool, ToolRegistry, ToolResult

__all__ = [
    "Agent",
    "AgentEvent",
    "AgentRunResult",
    "AgentStep",
    "InMemoryStore",
    "MemoryConflictError",
    "MemoryStore",
]


@t.runtime_checkable
class MemoryStore(t.Protocol):
    """Persistence contract for multi-turn agent conversation history."""

    def load(self, session_id: str) -> list[Message]: ...
    def save(
        self,
        session_id: str,
        messages: t.Sequence[Message],
        *,
        expected_generation: int | None = None,
    ) -> None: ...
    def clear(self, session_id: str) -> None: ...


class MemoryConflictError(SlowAPIError):
    """Raised when a conditional memory save detects a concurrent update."""


class InMemoryStore:
    """Thread-safe in-process conversation store with an optional turn cap."""

    def __init__(self, *, max_messages: int = 100, max_sessions: int = 10_000) -> None:
        self._sessions: dict[str, list[Message]] = {}
        self._lock = threading.Lock()
        self.max_messages = max_messages
        self.max_sessions = max_sessions

    def load(self, session_id: str) -> list[Message]:
        with self._lock:
            return list(self._sessions.get(session_id, ()))

    def save(
        self,
        session_id: str,
        messages: t.Sequence[Message],
        *,
        expected_generation: int | None = None,
    ) -> None:
        with self._lock:
            if (
                self.max_sessions > 0
                and session_id not in self._sessions
                and len(self._sessions) >= self.max_sessions
            ):
                oldest = next(iter(self._sessions))
                del self._sessions[oldest]
            trimmed = (
                list(messages)[-self.max_messages :] if self.max_messages > 0 else list(messages)
            )
            self._sessions[session_id] = trimmed

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


@dataclass(slots=True)
class AgentStep:
    """Audit record for a single reasoning / tool-call step."""

    step: int
    response: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[dict[str, t.Any]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, t.Any]:
        return {
            "step": self.step,
            "response": self.response,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "tool_results": self.tool_results,
            "usage": self.usage.to_dict(),
            "duration_ms": self.duration_ms,
        }


@dataclass(slots=True)
class AgentEvent:
    """Real-time event emitted by :meth:`Agent.astream` for SSE clients."""

    event: str
    data: dict[str, t.Any]
    id: str | None = None

    def to_sse(self) -> SSEEvent:
        return SSEEvent(event=self.event, data=self.data, id=self.id)


@dataclass
class AgentRunResult:
    """Final outcome of an agent run."""

    run_id: str
    output: t.Any
    raw_text: str
    status: str  # "completed" | "max_steps" | "budget_exceeded" | "approval_required" | "error"
    steps: list[AgentStep] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    session_id: str | None = None
    duration_ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, t.Any]:
        payload: dict[str, t.Any] = {
            "run_id": self.run_id,
            "status": self.status,
            "output": self.output,
            "raw_text": self.raw_text,
            "steps": [s.to_dict() for s in self.steps],
            "usage": self.usage.to_dict(),
            "duration_ms": self.duration_ms,
        }
        if self.session_id is not None:
            payload["session_id"] = self.session_id
        if self.error is not None:
            payload["error"] = self.error
        return payload


ApprovalHook = t.Callable[[ToolCall, Tool], bool | t.Awaitable[bool]]


class Agent:
    """A composable, observable tool-calling agent."""

    def __init__(
        self,
        *,
        name: str = "agent",
        provider: LLMProvider,
        instructions: str = "",
        tools: t.Sequence[Tool | t.Callable[..., t.Any]] | ToolRegistry = (),
        memory: MemoryStore | None = None,
        output_type: type[t.Any] | None = None,
        max_steps: int = 10,
        max_tool_calls: int = 25,
        max_tokens: int | None = None,
        max_output_retries: int = 2,
        timeout_seconds: float | None = None,
        temperature: float | None = None,
        detect_loops: bool = True,
        approval_hook: ApprovalHook | None = None,
        on_step: t.Callable[[AgentStep], t.Any] | None = None,
    ) -> None:
        self.name = name
        self.provider = provider
        self.instructions = instructions
        self.registry = tools if isinstance(tools, ToolRegistry) else ToolRegistry(tools)
        self.memory = memory
        self.output_type = output_type
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls
        self.max_tokens = max_tokens
        self.max_output_retries = max_output_retries
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.detect_loops = detect_loops
        self.approval_hook = approval_hook
        self.on_step = on_step

    def tool(self, **kwargs: t.Any) -> t.Callable[[t.Callable[..., t.Any]], t.Callable[..., t.Any]]:
        """Register a tool directly on this agent."""
        return self.registry.tool(**kwargs)

    def _build_initial_messages(
        self,
        prompt: str,
        *,
        session_id: str | None,
        history: t.Sequence[Message] | None,
        history_loaded: bool = False,
    ) -> list[Message]:
        messages: list[Message] = []
        if self.instructions:
            messages.append(Message(role="system", content=self.instructions))
        if history is not None:
            messages.extend(history)
        elif not history_loaded and session_id and self.memory is not None:
            messages.extend(self.memory.load(session_id))
        messages.append(Message(role="user", content=prompt))
        return messages

    def _response_format(self) -> dict[str, t.Any] | None:
        if self.output_type is None:
            return None
        from ..validation import json_schema_for

        defs: dict[str, t.Any] = {}
        schema = json_schema_for(self.output_type, defs)
        if not schema:
            return {"type": "json_object"}
        if defs:
            schema["$defs"] = defs
        return {
            "type": "json_schema",
            "json_schema": {
                "name": getattr(self.output_type, "__name__", "output"),
                "schema": schema,
            },
        }

    async def _call_provider(
        self,
        messages: list[Message],
        tool_schemas: list[dict[str, t.Any]],
        response_format: dict[str, t.Any] | None,
    ) -> LLMResponse:
        acomplete = getattr(self.provider, "acomplete", None)
        if acomplete is not None and is_async_callable(acomplete):
            return await acomplete(
                messages,
                tools=tool_schemas,
                temperature=self.temperature,
                response_format=response_format,
            )
        from ..concurrency import run_in_threadpool

        return await run_in_threadpool(
            self.provider.complete,
            messages,
            tools=tool_schemas,
            temperature=self.temperature,
            response_format=response_format,
        )

    def _save_memory(
        self,
        session_id: str | None,
        messages: list[Message],
        *,
        expected_generation: int | None = None,
    ) -> None:
        if session_id and self.memory is not None:
            # Do not persist the system prompt repeatedly across turns.
            non_system = [m for m in messages if m.role != "system"]
            if expected_generation is not None:
                self.memory.save(session_id, non_system, expected_generation=expected_generation)
            else:
                self.memory.save(session_id, non_system)

    async def clear_session(self, session_id: str) -> None:
        """Clear persisted history for ``session_id``.

        Offloaded to a worker thread for stores that declare themselves
        offload-safe, mirroring :meth:`_save_memory`.
        """
        if self.memory is None:
            return
        if getattr(self.memory, "offload_safe", False):
            from ..concurrency import run_in_threadpool

            task = asyncio.create_task(run_in_threadpool(self.memory.clear, session_id))
            cancelled: asyncio.CancelledError | None = None
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError as exc:
                    if task.cancelled():
                        raise
                    cancelled = exc
                except Exception:
                    break  # The worker failed; its error is handled below.
            if cancelled is not None:
                if not task.cancelled():
                    task.exception()  # Mark any worker error as retrieved.
                raise cancelled
            task.result()
        else:
            self.memory.clear(session_id)

    async def _execute_loop(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        history: t.Sequence[Message] | None = None,
        container: Container | None = None,
        context: t.Any = None,
        emit: t.Callable[[AgentEvent], t.Awaitable[None]] | None = None,
    ) -> AgentRunResult:
        run_id = uuid.uuid4().hex
        started = time.perf_counter()
        loaded_generation: int | None = None
        history_loaded = False
        if session_id and self.memory is not None:
            loader = getattr(self.memory, "load_with_generation", None)
            offload_safe = getattr(self.memory, "offload_safe", False)
            if history is None:
                if callable(loader):
                    if offload_safe:
                        from ..concurrency import run_in_threadpool

                        loaded_history, loaded_generation = await run_in_threadpool(
                            loader, session_id
                        )
                    else:
                        loaded_history, loaded_generation = loader(session_id)
                    history = loaded_history
                    history_loaded = True
                elif offload_safe:
                    from ..concurrency import run_in_threadpool

                    history = await run_in_threadpool(self.memory.load, session_id)
                    history_loaded = True
            elif callable(loader):
                generation_reader = getattr(self.memory, "generation", None)
                if callable(generation_reader):
                    if offload_safe:
                        from ..concurrency import run_in_threadpool

                        loaded_generation = await run_in_threadpool(generation_reader, session_id)
                    else:
                        loaded_generation = generation_reader(session_id)
                elif offload_safe:
                    from ..concurrency import run_in_threadpool

                    _, loaded_generation = await run_in_threadpool(loader, session_id)
                else:
                    _, loaded_generation = loader(session_id)
        messages = self._build_initial_messages(
            prompt,
            session_id=session_id,
            history=history,
            history_loaded=history_loaded,
        )
        tool_schemas = self.registry.to_openai_schemas()
        response_format = self._response_format()
        budget = TokenBudget(max_total_tokens=self.max_tokens)
        steps: list[AgentStep] = []
        total_tool_calls = 0
        output_retries = 0
        seen_signatures: set[str] = set()
        seq = 0

        async def _emit(event_name: str, data: dict[str, t.Any]) -> None:
            nonlocal seq
            seq += 1
            if emit is not None:
                await emit(AgentEvent(event=event_name, data=data, id=f"{run_id}:{seq}"))

        await _emit("run_start", {"run_id": run_id, "agent": self.name, "session_id": session_id})

        for step_num in range(1, self.max_steps + 1):
            step_start = time.perf_counter()
            llm_resp = await self._call_provider(messages, tool_schemas, response_format)
            try:
                budget.record(llm_resp.usage)
            except LLMProviderError as exc:
                duration_ms = round((time.perf_counter() - started) * 1000, 2)
                result = AgentRunResult(
                    run_id=run_id,
                    output=None,
                    raw_text=llm_resp.content,
                    status="budget_exceeded",
                    steps=steps,
                    messages=messages,
                    usage=budget.used,
                    session_id=session_id,
                    duration_ms=duration_ms,
                    error=str(exc),
                )
                await _emit("error", {"run_id": run_id, "status": result.status, "error": str(exc)})
                return result

            messages.append(llm_resp.to_message())
            step_record = AgentStep(
                step=step_num,
                response=llm_resp.content,
                tool_calls=list(llm_resp.tool_calls),
                usage=llm_resp.usage,
            )

            if llm_resp.tool_calls:
                for tc in llm_resp.tool_calls:
                    total_tool_calls += 1
                    if total_tool_calls > self.max_tool_calls:
                        err = f"Exceeded max_tool_calls ({self.max_tool_calls})"
                        duration_ms = round((time.perf_counter() - started) * 1000, 2)
                        result = AgentRunResult(
                            run_id=run_id,
                            output=None,
                            raw_text=llm_resp.content,
                            status="max_steps",
                            steps=steps,
                            messages=messages,
                            usage=budget.used,
                            session_id=session_id,
                            duration_ms=duration_ms,
                            error=err,
                        )
                        await _emit(
                            "error", {"run_id": run_id, "status": result.status, "error": err}
                        )
                        return result

                    sig = f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True, default=_default_json)}"
                    if self.detect_loops and sig in seen_signatures:
                        tool_res = ToolResult(
                            content=f"Loop detected: tool '{tc.name}' was already called with identical arguments. Provide a final answer or try different arguments.",
                            is_error=True,
                        )
                    else:
                        seen_signatures.add(sig)
                        await _emit(
                            "tool_call",
                            {"run_id": run_id, "step": step_num, "tool_call": tc.to_dict()},
                        )
                        registered = self.registry.get(tc.name)
                        if registered is None:
                            tool_res = ToolResult(
                                content=f"Unknown tool '{tc.name}'. Available: {sorted(t.name for t in self.registry)}",
                                is_error=True,
                            )
                        elif registered.require_approval:
                            approved = False
                            if self.approval_hook is not None:
                                approved = bool(
                                    await maybe_await(self.approval_hook(tc, registered))
                                )
                            if not approved:
                                duration_ms = round((time.perf_counter() - started) * 1000, 2)
                                await _emit(
                                    "approval_required",
                                    {
                                        "run_id": run_id,
                                        "step": step_num,
                                        "tool_call": tc.to_dict(),
                                    },
                                )
                                return AgentRunResult(
                                    run_id=run_id,
                                    output={"pending_tool_call": tc.to_dict()},
                                    raw_text=llm_resp.content,
                                    status="approval_required",
                                    steps=[*steps, step_record],
                                    messages=messages,
                                    usage=budget.used,
                                    session_id=session_id,
                                    duration_ms=duration_ms,
                                )
                            tool_res = await registered.invoke(
                                tc.arguments, container=container, context=context
                            )
                        else:
                            tool_res = await registered.invoke(
                                tc.arguments, container=container, context=context
                            )

                    res_text = tool_res.as_text()
                    step_record.tool_results.append(
                        {
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "is_error": tool_res.is_error,
                            "content": res_text,
                            "duration_ms": tool_res.duration_ms,
                        }
                    )
                    messages.append(
                        Message(
                            role="tool",
                            name=tc.name,
                            tool_call_id=tc.id,
                            content=res_text,
                        )
                    )
                    await _emit(
                        "tool_result",
                        {
                            "run_id": run_id,
                            "step": step_num,
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "is_error": tool_res.is_error,
                            "content": res_text,
                            "duration_ms": tool_res.duration_ms,
                        },
                    )

                step_record.duration_ms = round((time.perf_counter() - step_start) * 1000, 2)
                steps.append(step_record)
                if self.on_step is not None:
                    await maybe_await(self.on_step(step_record))
                await _emit("step", step_record.to_dict())
                continue

            # Final answer candidate.
            step_record.duration_ms = round((time.perf_counter() - step_start) * 1000, 2)
            steps.append(step_record)
            if self.on_step is not None:
                await maybe_await(self.on_step(step_record))
            if llm_resp.content:
                await _emit(
                    "token", {"run_id": run_id, "step": step_num, "delta": llm_resp.content}
                )

            parsed_output: t.Any = llm_resp.content
            if self.output_type is not None:
                try:
                    parsed_output = parse_structured_output(llm_resp.content, self.output_type)
                except ValidationError as exc:
                    if output_retries < self.max_output_retries:
                        output_retries += 1
                        messages.append(
                            Message(
                                role="user",
                                content=(
                                    "Your previous response did not match the required JSON schema. "
                                    f"Errors: {json.dumps(exc.errors)}. "
                                    "Respond with ONLY valid JSON matching the schema."
                                ),
                            )
                        )
                        continue
                    duration_ms = round((time.perf_counter() - started) * 1000, 2)
                    result = AgentRunResult(
                        run_id=run_id,
                        output=None,
                        raw_text=llm_resp.content,
                        status="error",
                        steps=steps,
                        messages=messages,
                        usage=budget.used,
                        session_id=session_id,
                        duration_ms=duration_ms,
                        error=f"Structured output validation failed: {exc.errors}",
                    )
                    await _emit(
                        "error", {"run_id": run_id, "status": "error", "error": result.error}
                    )
                    return result

            # Persist. Legacy stores (e.g. InMemoryStore) must stay on the
            # event-loop thread to preserve affinity with load(); only
            # offload-safe stores (e.g. SQLiteMemoryStore) run in a worker so
            # blocking SQLite I/O cannot stall other tasks.
            if session_id and self.memory is not None:
                try:
                    if getattr(self.memory, "offload_safe", False):
                        from ..concurrency import run_in_threadpool

                        await run_in_threadpool(
                            self._save_memory,
                            session_id,
                            messages,
                            expected_generation=loaded_generation,
                        )
                    else:
                        self._save_memory(
                            session_id,
                            messages,
                            expected_generation=loaded_generation,
                        )
                except MemoryConflictError as exc:
                    # Scope suppression to the stream that actually received
                    # the error so an outer stream can still emit its own.
                    if emit is not None:
                        exc._slowfw_emit = emit
                    await _emit("error", {"run_id": run_id, "status": "error", "error": str(exc)})
                    raise
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            result = AgentRunResult(
                run_id=run_id,
                output=parsed_output,
                raw_text=llm_resp.content,
                status="completed",
                steps=steps,
                messages=messages,
                usage=budget.used,
                session_id=session_id,
                duration_ms=duration_ms,
            )
            await _emit("done", result.to_dict())
            return result

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        result = AgentRunResult(
            run_id=run_id,
            output=None,
            raw_text="",
            status="max_steps",
            steps=steps,
            messages=messages,
            usage=budget.used,
            session_id=session_id,
            duration_ms=duration_ms,
            error=f"Agent exceeded max_steps ({self.max_steps})",
        )
        await _emit("error", {"run_id": run_id, "status": "max_steps", "error": result.error})
        return result

    async def run(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        history: t.Sequence[Message] | None = None,
        container: Container | None = None,
        context: t.Any = None,
    ) -> AgentRunResult:
        """Run the agent asynchronously with optional timeout enforcement."""
        coro = self._execute_loop(
            prompt,
            session_id=session_id,
            history=history,
            container=container,
            context=context,
        )
        if self.timeout_seconds is not None:
            try:
                return await asyncio.wait_for(coro, timeout=self.timeout_seconds)
            except (TimeoutError, asyncio.TimeoutError):
                return AgentRunResult(
                    run_id=uuid.uuid4().hex,
                    output=None,
                    raw_text="",
                    status="error",
                    session_id=session_id,
                    error=f"Agent timed out after {self.timeout_seconds}s",
                )
        return await coro

    def clear_session_sync(self, session_id: str) -> None:
        """Synchronous wrapper for :meth:`clear_session` (WSGI / script callers)."""
        return run_coroutine_sync(self.clear_session(session_id))

    def run_sync(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        history: t.Sequence[Message] | None = None,
        container: Container | None = None,
        context: t.Any = None,
    ) -> AgentRunResult:
        """Synchronous convenience wrapper for WSGI / CLI / script callers."""
        return run_coroutine_sync(
            self.run(
                prompt,
                session_id=session_id,
                history=history,
                container=container,
                context=context,
            )
        )

    async def astream(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        history: t.Sequence[Message] | None = None,
        container: Container | None = None,
        context: t.Any = None,
    ) -> t.AsyncIterator[AgentEvent]:
        """Yield :class:`AgentEvent` frames as the agent executes."""
        queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()

        async def emit(event: AgentEvent) -> None:
            await queue.put(event)

        async def runner() -> None:
            try:
                await self._execute_loop(
                    prompt,
                    session_id=session_id,
                    history=history,
                    container=container,
                    context=context,
                    emit=emit,
                )
            except Exception as exc:
                if getattr(exc, "_slowfw_emit", None) is not emit:
                    await queue.put(
                        AgentEvent(event="error", data={"error": f"{type(exc).__name__}: {exc}"})
                    )
            finally:
                await queue.put(None)

        task = asyncio.create_task(runner())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not task.done():
                task.cancel()

    def event_stream_response(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        history: t.Sequence[Message] | None = None,
        container: Container | None = None,
        context: t.Any = None,
    ) -> EventSourceResponse:
        """Return an :class:`EventSourceResponse` streaming this agent run."""

        async def events() -> t.AsyncIterator[SSEEvent]:
            async for ev in self.astream(
                prompt,
                session_id=session_id,
                history=history,
                container=container,
                context=context,
            ):
                yield ev.to_sse()

        return EventSourceResponse(events())

    def as_tool(self, *, name: str | None = None, description: str | None = None) -> Tool:
        """Expose this agent as a callable :class:`Tool` for multi-agent orchestration."""
        agent_self = self

        async def delegate(prompt: str, session_id: str | None = None) -> str:
            res = await agent_self.run(prompt, session_id=session_id)
            if res.status != "completed":
                raise RuntimeError(
                    res.error or f"Sub-agent '{agent_self.name}' ended with {res.status}"
                )
            return (
                res.raw_text
                if isinstance(res.output, str)
                else json.dumps(res.output, default=_default_json)
            )

        return Tool(
            delegate,
            name=name or f"ask_{self.name}",
            description=description
            or self.instructions
            or f"Delegate a task to the {self.name} agent.",
        )
