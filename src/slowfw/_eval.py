"""Deterministic, per-case checks for the eval command."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import Any
from weakref import WeakValueDictionary

from .ai import Agent, AgentRunResult, MockLLMProvider
from .concurrency import is_async_callable
from .exceptions import ConfigurationError
from .response import _default_json


def _encode(value: Any) -> str:
    # Ignore object key order without treating JSON true and 1 as equal.
    return json.dumps(value, sort_keys=True, allow_nan=False)


class _UnorderedModelOutput(ValueError):
    hint = "Use ordered lists instead of sets in Pydantic output fields."


def _validate_model_output(value: Any) -> None:
    """Check the raw fields before a serializer can reorder or replace them."""
    if isinstance(value, (set, frozenset)):
        raise _UnorderedModelOutput(_UnorderedModelOutput.hint)
    if hasattr(type(value), "model_fields"):
        for name in type(value).model_fields:
            _validate_model_output(getattr(value, name, None))
        if value.model_extra:
            _validate_model_output(value.model_extra)
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            _validate_model_output(getattr(value, field.name))
    elif isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            # Only Pydantic models reach here. Convert just the keys so field
            # serializers still run once and enum and tuple keys use JSON names.
            from pydantic_core import to_jsonable_python

            if len(to_jsonable_python(dict.fromkeys(value))) != len(value):
                raise ValueError("duplicate JSON object key after conversion")
        for item in value.values():
            _validate_model_output(item)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for item in value:
            _validate_model_output(item)


def _canonical(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float)):
        return value
    if isinstance(value, dict):
        # Coercion can produce mixed key types. Convert to JSON names before sorting.
        result = {}
        for key, item in value.items():
            if key is not None and not isinstance(key, (str, int, float)):
                raise TypeError("unsupported JSON object key")
            name = key if isinstance(key, str) else _encode(key)
            if name in result:
                raise ValueError("duplicate JSON object key after conversion")
            result[name] = _canonical(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonical(item) for item in value]
        if len(items) > 1:
            items.sort(key=_encode)
        return items
    if hasattr(value, "model_dump"):
        _validate_model_output(value)
        return _default_json(value)
    return _canonical(_default_json(value))


def _json(value: Any) -> str:
    return _encode(_canonical(value))


@dataclass
class _Case:
    prompt: str
    expected_tools: list[str] | None
    expected_output_json: str | None


def _parse_case(line: str) -> _Case:
    data = json.loads(line)
    if not isinstance(data, dict):
        raise ValueError("provide one JSON object per line")
    unknown = data.keys() - {"prompt", "expected_tools", "expected_output"}
    if unknown:
        raise ValueError(f"remove unknown fields: {sorted(unknown)}")
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("provide a non-empty 'prompt' string")
    if "expected_tools" not in data and "expected_output" not in data:
        raise ValueError("provide 'expected_tools', 'expected_output' or both")
    tools = data.get("expected_tools")
    if "expected_tools" in data and (
        not isinstance(tools, list) or not all(isinstance(t, str) and t.strip() for t in tools)
    ):
        raise ValueError("'expected_tools' must be a list of tool names")
    output = _encode(data["expected_output"]) if "expected_output" in data else None
    return _Case(prompt, tools, output)


async def _run_agent(agent: Agent, prompt: str) -> AgentRunResult | SystemExit:
    previous = agent._isolate_step_hooks
    agent._isolate_step_hooks = True
    try:
        return await agent.run(prompt)
    except SystemExit as exc:
        # On Python 3.10/3.11 wait_for runs the agent in a child task. Consume its
        # exit here too, or asyncio can log the exception message during shutdown.
        return exc
    finally:
        agent._isolate_step_hooks = previous


def _run_case(agent: Agent, case: _Case, line: int) -> dict[str, Any]:
    try:
        # Keep SystemExit on the CLI thread. In run_sync it can stop the shared loop.
        run = asyncio.run(_run_agent(agent, case.prompt))
        if isinstance(run, SystemExit):
            raise run
    except (Exception, SystemExit, asyncio.CancelledError) as exc:
        # Fail only this case if a provider or hook raises. Keep prompts out of the report.
        return {
            "line": line,
            "status": "error",
            "error": type(exc).__name__,
            "tools": [],
            "tool_errors": [],
            "checks": {},
            "passed": False,
        }

    tools = [call.name for step in run.steps for call in step.tool_calls]
    checks = {}
    diagnostics = {}
    if case.expected_tools is not None:
        checks["tools"] = tools == case.expected_tools
    if case.expected_output_json is not None:
        try:
            checks["output"] = _json(run.output) == case.expected_output_json
        except _UnorderedModelOutput:
            checks["output"] = False
            diagnostics["hint"] = _UnorderedModelOutput.hint
        except (Exception, SystemExit, asyncio.CancelledError):
            # A fixture's custom serializer can fail even after a successful run.
            checks["output"] = False

    # The agent can finish with a final answer even after a failed tool invocation.
    tool_errors = [r["name"] for step in run.steps for r in step.tool_results if r["is_error"]]
    return {
        "line": line,
        "status": run.status,
        "tools": tools,
        "tool_errors": tool_errors,
        "checks": checks,
        **diagnostics,
        "passed": run.status == "completed" and not tool_errors and all(checks.values()),
    }


def _load_cases(dataset: str) -> list[tuple[int, _Case]]:
    """Validate every line before a fixture can execute any tools."""
    validated = []
    with open(dataset, encoding="utf-8") as cases:
        for number, line in enumerate(cases, 1):
            if not line.strip():
                continue
            try:
                case = _parse_case(line)
            except (ValueError, RecursionError) as exc:
                raise ConfigurationError(f"{dataset}:{number}: {exc}") from exc
            validated.append((number, case))
    if not validated:
        raise ConfigurationError(f"{dataset}: provide at least one evaluation case")
    return validated


def run_eval(
    factory: Callable[[], Agent], dataset: str, threshold: float, timeout: float = 30.0
) -> dict[str, Any]:
    """Use a fresh fixture per prompt so scripted responses never carry over."""
    if not callable(factory) or is_async_callable(factory):
        raise ConfigurationError(
            "provide a synchronous zero-argument factory, e.g. fixture:make_agent"
        )
    # Track only live instances. Python can reuse IDs after garbage collection.
    seen: WeakValueDictionary[int, object] = WeakValueDictionary()
    results = []
    for number, case in _load_cases(dataset):
        try:
            agent = factory()
        except (Exception, SystemExit, asyncio.CancelledError) as exc:
            raise ConfigurationError(
                f"{dataset}:{number}: check the agent factory ({type(exc).__name__})"
            ) from None
        if not isinstance(agent, Agent) or not isinstance(agent.provider, MockLLMProvider):
            raise ConfigurationError("return an Agent with a MockLLMProvider from the factory")
        if id(agent) in seen or id(agent.provider) in seen:
            raise ConfigurationError(
                f"{dataset}:{number}: return a fresh Agent and MockLLMProvider for each case"
            )
        seen[id(agent)] = agent
        seen[id(agent.provider)] = agent.provider
        if agent.timeout_seconds is None:
            agent.timeout_seconds = timeout
        limit = agent.timeout_seconds
        # Compare before float conversion so even oversized integers are diagnosed.
        if (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not 0 < limit <= sys.float_info.max
        ):
            raise ConfigurationError(
                f"{dataset}:{number}: set timeout_seconds to a positive finite number"
            )
        results.append(_run_case(agent, case, number))

    passed = sum(result["passed"] for result in results)
    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": passed / len(results),
        "threshold": threshold,
        "results": results,
    }
