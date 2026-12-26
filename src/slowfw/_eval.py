"""Deterministic, per-case checks for the eval command."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .ai import Agent, MockLLMProvider
from .concurrency import is_async_callable
from .exceptions import ConfigurationError
from .response import _default_json


def _json(value: Any) -> str:
    # Ignore object key order without treating JSON true and 1 as equal.
    return json.dumps(value, sort_keys=True, allow_nan=False, default=_default_json)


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


def _run_case(agent: Agent, case: _Case, line: int) -> dict[str, Any]:
    try:
        run = agent.run_sync(case.prompt)
    except Exception as exc:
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
        except (TypeError, ValueError):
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


def run_eval(factory: Callable[[], Agent], dataset: str, threshold: float) -> dict[str, Any]:
    """Use a fresh fixture per prompt so scripted responses never carry over."""
    if not callable(factory) or is_async_callable(factory):
        raise ConfigurationError(
            "provide a synchronous zero-argument factory, e.g. fixture:make_agent"
        )
    results = []
    with open(dataset, encoding="utf-8") as cases:
        for number, line in enumerate(cases, 1):
            if not line.strip():
                continue
            try:
                case = _parse_case(line)
            except ValueError as exc:
                raise ConfigurationError(f"{dataset}:{number}: {exc}") from exc

            try:
                agent = factory()
            except Exception as exc:
                raise ConfigurationError(
                    f"{dataset}:{number}: check the agent factory: {exc}"
                ) from exc
            if not isinstance(agent, Agent) or not isinstance(agent.provider, MockLLMProvider):
                raise ConfigurationError("return an Agent with a MockLLMProvider from the factory")
            results.append(_run_case(agent, case, number))

    if not results:
        raise ConfigurationError(f"{dataset}: provide at least one evaluation case")
    passed = sum(result["passed"] for result in results)
    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": passed / len(results),
        "threshold": threshold,
        "results": results,
    }
