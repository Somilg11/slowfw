"""Deterministic, per-case checks for the eval command."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from weakref import WeakValueDictionary

from .ai import Agent, AgentRunResult, MockLLMProvider
from .concurrency import is_async_callable
from .exceptions import ConfigurationError
from .response import _default_json


def _canonical(value: Any) -> Any:
    # The encoder also calls this for sets nested inside dataclass fields.
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=_json)
    return _default_json(value)


def _json(value: Any) -> str:
    # Ignore object key order without treating JSON true and 1 as equal.
    return json.dumps(value, sort_keys=True, allow_nan=False, default=_canonical)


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
    output = _json(data["expected_output"]) if "expected_output" in data else None
    return _Case(prompt, tools, output)


async def _run_agent(agent: Agent, prompt: str) -> AgentRunResult | SystemExit:
    # On Python 3.10/3.11 wait_for runs the agent in a child task. Consume its
    # exit here too, or asyncio can log the exception message during shutdown.
    try:
        return await agent.run(prompt)
    except SystemExit as exc:
        return exc


def _run_case(agent: Agent, case: _Case, line: int) -> dict[str, Any]:
    try:
        # Keep SystemExit on the CLI thread. In run_sync it can stop the shared loop.
        run = asyncio.run(_run_agent(agent, case.prompt))
        if isinstance(run, SystemExit):
            raise run
    except (Exception, SystemExit) as exc:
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
    if case.expected_tools is not None:
        checks["tools"] = tools == case.expected_tools
    if case.expected_output_json is not None:
        try:
            checks["output"] = _json(run.output) == case.expected_output_json
        except (TypeError, ValueError, RecursionError):
            # Non-finite numbers can survive parsing but cannot represent a JSON answer.
            checks["output"] = False

    # The agent can finish with a final answer even after a failed tool invocation.
    tool_errors = [r["name"] for step in run.steps for r in step.tool_results if r["is_error"]]
    return {
        "line": line,
        "status": run.status,
        "tools": tools,
        "tool_errors": tool_errors,
        "checks": checks,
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
        except (Exception, SystemExit) as exc:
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
        if not math.isfinite(agent.timeout_seconds) or agent.timeout_seconds <= 0:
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
