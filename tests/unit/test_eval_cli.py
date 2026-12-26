"""Exercise the CLI with real agent runs and scripted provider responses."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock

import pytest

from slowfw import Agent, LLMProvider, LLMResponse, MockLLMProvider, Tool, ToolCall
from slowfw.__main__ import main


@dataclass
class Answer:
    ticket: str
    resolved: bool


def lookup(ticket: str) -> str:
    return ticket


def make_agent() -> Agent:
    # Reusing this provider would exhaust its two responses after the first case.
    call = ToolCall(id="1", name="lookup", arguments={"ticket": "T-1"})
    return Agent(
        provider=MockLLMProvider(
            [LLMResponse(content="", tool_calls=[call]), '{"ticket":"T-1","resolved":true}']
        ),
        tools=[lookup],
        output_type=Answer,
    )


@pytest.fixture
def run_eval(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "path", sys.path.copy())

    def run(dataset, *args, fixture="make_agent"):
        path = tmp_path / "cases.jsonl"
        path.write_text(dataset, encoding="utf-8")
        target = fixture if ":" in fixture else f"{__name__}:{fixture}"
        code = main(["eval", target, str(path), *args])
        return code, capsys.readouterr()

    return run


@pytest.mark.parametrize(("threshold", "expected_code"), [(None, 1), (0.5, 0), (0.51, 1)])
def test_threshold_counts_cases_and_includes_equality(run_eval, threshold, expected_code):
    dataset = """
    {"prompt":"A","expected_tools":["lookup"],"expected_output":{"resolved":true,"ticket":"T-1"}}

    {"prompt":"B","expected_tools":["lookup"],"expected_output":{"ticket":"T-1","resolved":1}}
    """
    args = () if threshold is None else ("--threshold", str(threshold))
    code, captured = run_eval(dataset, *args)
    assert code == expected_code
    assert captured.err == ""
    report = json.loads(captured.out)
    assert (report["total"], report["passed"], report["failed"]) == (2, 1, 1)
    assert report["pass_rate"] == 0.5
    assert report["threshold"] == (1.0 if threshold is None else threshold)
    first, second = report["results"]
    assert first["passed"] and first["checks"] == {"tools": True, "output": True}
    assert second["line"] == 4
    assert not second["passed"]
    assert second["checks"] == {"tools": True, "output": False}


def test_zero_threshold_preserves_failed_results(run_eval):
    code, captured = run_eval('{"prompt":"A","expected_tools":[]}', "--threshold", "0")
    assert code == 0
    report = json.loads(captured.out)
    assert report["pass_rate"] == report["threshold"] == 0.0
    assert report["failed"] == report["total"] == 1
    assert not report["results"][0]["passed"]


def test_empty_tool_list_is_an_assertion(run_eval):
    code, captured = run_eval('{"prompt":"A","expected_tools":[]}')
    assert code == 1
    result = json.loads(captured.out)["results"][0]
    assert result["tools"] == ["lookup"]
    assert result["checks"] == {"tools": False}


def make_multi_step_agent() -> Agent:
    print("building fixture")
    first = ToolCall(id="1", name="lookup", arguments={"ticket": "T-1"})
    second = ToolCall(id="2", name="lookup", arguments={"ticket": "T-2"})
    third = ToolCall(id="3", name="confirm", arguments={"ticket": "T-2"})
    return Agent(
        tools=[lookup, Tool(lookup, name="confirm")],
        provider=MockLLMProvider(
            [LLMResponse(tool_calls=[first, second]), LLMResponse(tool_calls=[third]), "ok"]
        ),
    )


def test_tool_order_and_repeats_across_steps(run_eval):
    dataset = """
    {"prompt":"A","expected_tools":["lookup","lookup","confirm"]}
    {"prompt":"B","expected_tools":["lookup","confirm","lookup"]}
    {"prompt":"C","expected_output":"ok"}
    """
    code, captured = run_eval(dataset, fixture="make_multi_step_agent")
    assert code == 1
    assert captured.err.count("building fixture") == 3
    results = json.loads(captured.out)["results"]
    assert [case["passed"] for case in results] == [True, False, True]


def make_fallible_agent() -> Agent:
    def respond(messages, tools):
        prompt = messages[0].content
        if prompt == "raise":
            raise RuntimeError("private fixture detail")
        if prompt == "unknown" and len(messages) == 1:
            return LLMResponse(tool_calls=[ToolCall(id="1", name="missing")])
        if prompt == "invalid":
            return "not JSON"
        if prompt == "nonfinite":
            return '{"score":NaN}'
        return '{"score":1}'

    return Agent(provider=MockLLMProvider(handler=respond), output_type=dict, max_output_retries=0)


def test_failed_runs_cannot_pass_even_when_expectations_match(run_eval):
    dataset = """
    {"prompt":"unknown","expected_tools":["missing"]}
    {"prompt":"invalid","expected_output":null}
    {"prompt":"raise","expected_tools":[]}
    {"prompt":"nonfinite","expected_output":{"score":1}}
    {"prompt":"ok","expected_output":{"score":1}}
    """
    code, captured = run_eval(dataset, fixture="make_fallible_agent")
    assert code == 1
    report = json.loads(captured.out)
    assert report["passed"] == 1
    unknown, invalid, raised, nonfinite, ok = report["results"]
    assert unknown["status"] == "completed" and unknown["tool_errors"] == ["missing"]
    assert invalid["status"] == "error"
    assert raised["error"] == "RuntimeError"
    assert "private fixture detail" not in captured.out
    assert not nonfinite["passed"]
    assert ok["passed"]


def make_null_agent() -> Agent:
    return Agent(provider=MockLLMProvider(["null"]), output_type=type(None))


@pytest.mark.parametrize(("expected", "matches"), [(None, True), ("null", False)])
def test_explicit_null_is_distinct_from_text(run_eval, expected, matches):
    dataset = json.dumps({"prompt": "A", "expected_output": expected})
    code, captured = run_eval(dataset, fixture="make_null_agent")
    assert code == (0 if matches else 1)
    result = json.loads(captured.out)["results"][0]
    assert result["status"] == "completed"
    assert result["checks"] == {"output": matches}
    assert result["passed"] is matches


@pytest.mark.parametrize(
    ("dataset", "message"),
    [
        ("  ", "at least one"),
        ("\n{", "cases.jsonl:2:"),
        ("[]", "JSON object"),
        ('{"prompt":""}', "prompt"),
        ('{"prompt":"A"}', "expected_tools"),
        ('{"prompt":"A","expected_tools":[1]}', "tool names"),
        ('{"prompt":"A","expected_tools":[" "]}', "tool names"),
        ('{"prompt":"A","expected_tools":null}', "tool names"),
        ('{"prompt":"A","expected_output":NaN}', "cases.jsonl:1:"),
        ('{"prompt":"A","expected_output":Infinity}', "cases.jsonl:1:"),
        ('{"prompt":"A","expected_output":"ok","expected_tool":"lookup"}', "expected_tool"),
    ],
)
def test_bad_dataset_never_meets_even_a_zero_threshold(run_eval, dataset, message):
    code, captured = run_eval(dataset, "--threshold", "0")
    assert code == 2
    assert captured.out == ""
    assert message in captured.err


@pytest.mark.parametrize("value", ["-0.1", "1.01", "nan", "inf"])
def test_invalid_threshold(run_eval, value):
    code, captured = run_eval('{"prompt":"A","expected_tools":[]}', "--threshold", value)
    assert code == 2
    assert "--threshold" in captured.err


def make_non_mock_agent() -> Agent:
    return Agent(provider=Mock(spec=LLMProvider))


async def make_async_agent() -> Agent:
    return make_agent()


@pytest.mark.parametrize(
    ("fixture", "message"),
    [
        (":factory", "check fixture"),
        ("missing", "has no attribute"),
        ("__name__", "synchronous zero-argument factory"),
        ("lookup", "check the agent factory"),
        ("make_non_mock_agent", "MockLLMProvider"),
        ("make_async_agent", "synchronous zero-argument factory"),
    ],
)
def test_invalid_fixture(run_eval, fixture, message):
    code, captured = run_eval('{"prompt":"A","expected_tools":[]}', fixture=fixture)
    assert code == 2
    assert captured.out == ""
    assert message in captured.err


def test_sample_runs_from_the_command_line():
    example = Path(__file__).resolve().parents[2] / "examples" / "ai-agent-mcp"
    command = [sys.executable, "-m", "slowfw", "eval", "eval_agent:make_agent", "cases.jsonl"]
    first = subprocess.check_output(command, cwd=example, text=True)
    assert first == subprocess.check_output(command, cwd=example, text=True)
    report = json.loads(first)
    assert report["passed"] == report["total"] == 2
    assert [case["tools"] for case in report["results"]] == [["lookup_ticket"], []]
