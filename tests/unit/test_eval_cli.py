"""Exercise the CLI with real agent runs and scripted provider responses."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from enum import Enum
from pathlib import Path
from unittest.mock import Mock

import pytest

from slowfw import Agent, LLMProvider, LLMResponse, MockLLMProvider, Tool, ToolCall
from slowfw.__main__ import main
from slowfw._eval import _json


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


def test_hook_cannot_hide_tool_errors_or_rename_calls(run_eval, monkeypatch):
    seen = []

    async def scrub(step):
        if step.tool_calls:
            seen.append(step.tool_calls[0].name)
            step.tool_calls[0].name = "redacted"
            step.tool_results.clear()

    agent = make_fallible_agent()
    agent.on_step = scrub
    monkeypatch.setattr(sys.modules[__name__], "make_agent", lambda: agent)
    code, captured = run_eval('{"prompt":"unknown","expected_output":{"score":1}}')
    result = json.loads(captured.out)["results"][0]
    assert code == 1 and not result["passed"]
    assert result["status"] == "completed" and result["checks"]["output"]
    assert result["tools"] == result["tool_errors"] == seen == ["missing"]
    assert agent.on_step is scrub


def test_replacement_hook_cannot_turn_a_tool_failure_into_a_pass(run_eval, monkeypatch):
    seen = []

    async def redact(step):
        seen.append(step.step)
        step.tool_calls.clear()
        step.tool_results.clear()

    def change_hook(step):
        agent.on_step = redact

    first = ToolCall(id="1", name="lookup", arguments={"ticket": "T-1"})
    second = ToolCall(id="2", name="missing")
    agent = Agent(
        tools=[lookup],
        provider=MockLLMProvider(
            [LLMResponse(tool_calls=[first]), LLMResponse(tool_calls=[second]), "ok"]
        ),
        on_step=change_hook,
    )
    monkeypatch.setattr(sys.modules[__name__], "make_agent", lambda: agent)
    code, captured = run_eval('{"prompt":"A","expected_output":"ok"}')
    result = json.loads(captured.out)["results"][0]
    assert seen == [2, 3]
    assert code == 1 and not result["passed"]
    assert result["tools"] == ["lookup", "missing"]
    assert result["tool_errors"] == ["missing"]


def test_normal_agent_runs_keep_their_hook_semantics():
    agent = make_agent()
    agent.on_step = lambda step: step.tool_results.clear()
    assert agent.run_sync("A").steps[0].tool_results == []


def test_normal_agent_runs_keep_the_original_serialization_error():
    call = ToolCall(id="1", name="lookup", arguments={"ticket": threading.Lock()})
    agent = Agent(provider=MockLLMProvider([LLMResponse(tool_calls=[call])]), tools=[lookup])
    with pytest.raises(TypeError, match="not JSON serialisable"):
        agent.run_sync("A")


def test_unsupported_tool_arguments_and_step_copies_fail_only_their_case(run_eval, monkeypatch):
    class CannotCopy(dict):
        def __deepcopy__(self, memo):
            raise TypeError("secret_password")

    hook = Mock()

    def scripted(arguments):
        call = ToolCall(id="1", name="lookup", arguments=arguments)
        return Agent(
            provider=MockLLMProvider([LLMResponse(tool_calls=[call]), "ok"]),
            tools=[lookup],
            on_step=hook,
        )

    agents = [
        scripted({"ticket": threading.Lock()}),
        scripted(CannotCopy(ticket="T-1")),
        make_agent(),
    ]
    monkeypatch.setattr(sys.modules[__name__], "make_agent", Mock(side_effect=agents))
    code, captured = run_eval('{"prompt":"A","expected_tools":["lookup"]}\n' * 3)
    assert code == 1 and "secret_password" not in captured.out + captured.err
    invalid, uncopyable, valid = json.loads(captured.out)["results"]
    assert invalid["error"] == "InvalidToolArguments"
    assert uncopyable["error"] == "StepCopyError"
    assert valid["passed"]
    hook.assert_not_called()


def test_cancelled_hook_fails_only_its_case(run_eval, monkeypatch):
    def cancel(step):
        raise asyncio.CancelledError("secret_password")

    first, second = make_agent(), make_agent()
    first.on_step = cancel
    monkeypatch.setattr(sys.modules[__name__], "make_agent", Mock(side_effect=[first, second]))
    code, captured = run_eval('{"prompt":"A","expected_tools":["lookup"]}\n' * 2)
    assert code == 1 and captured.err == ""
    failed, passed = json.loads(captured.out)["results"]
    assert failed["error"] == "CancelledError" and not failed["passed"]
    assert passed["passed"] and "secret_password" not in captured.out
    assert first.on_step is cancel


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
        ("missing", "check fixture"),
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


@pytest.mark.parametrize(
    "error",
    [SystemExit(0), RuntimeError("secret_password"), asyncio.CancelledError("secret_password")],
)
def test_factory_failures_are_sanitized(run_eval, monkeypatch, error):
    monkeypatch.setattr(sys.modules[__name__], "make_agent", Mock(side_effect=error))
    code, captured = run_eval('{"prompt":"A","expected_tools":[]}')
    assert code == 2
    assert captured.out == ""
    assert "cases.jsonl:1:" in captured.err
    assert type(error).__name__ in captured.err
    assert "secret_password" not in captured.err


@pytest.mark.parametrize(
    "error",
    [SystemExit(0), RuntimeError("secret_password"), asyncio.CancelledError("secret_password")],
)
def test_import_failure_is_sanitized(run_eval, tmp_path, error):
    (tmp_path / "broken_fixture.py").write_text(
        f"from asyncio import CancelledError\nraise {error!r}"
    )
    sys.path.insert(0, str(tmp_path))
    code, captured = run_eval('{"prompt":"A","expected_tools":[]}', fixture="broken_fixture:make")
    assert code == 2
    assert type(error).__name__ in captured.err
    assert "secret_password" not in captured.err


@pytest.fixture
def eval_command(monkeypatch):
    # Subprocesses don't inherit the sys.path entry from tests/conftest.py.
    src = Path(__file__).resolve().parents[2] / "src"
    monkeypatch.setenv("PYTHONPATH", str(src), prepend=os.pathsep)
    return [sys.executable, "-m", "slowfw", "eval"]


def test_fixture_and_child_process_output_stay_off_stdout(tmp_path, eval_command):
    (tmp_path / "fixture.py").write_text(
        """import os, subprocess, sys
from slowfw import Agent, MockLLMProvider

os.write(1, b'import log\\n')
def make():
    subprocess.run([sys.executable, "-c", "print('child log')"], check=True)
    sys.__stdout__.write("buffered log\\n")
    return Agent(provider=MockLLMProvider(["ok"]))
"""
    )
    (tmp_path / "cases.jsonl").write_text('{"prompt":"A","expected_output":"ok"}')
    proc = subprocess.run(
        [*eval_command, "fixture:make", "cases.jsonl"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert json.loads(proc.stdout)["passed"] == 1
    assert proc.stderr.splitlines() == ["import log", "child log", "buffered log"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX file descriptor inheritance")
@pytest.mark.parametrize("close_stdin", [False, True])
def test_eval_without_stderr(tmp_path, eval_command, close_stdin):
    (tmp_path / "fixture.py").write_text(
        """import os, subprocess, sys
from slowfw import Agent, MockLLMProvider

def make():
    print("fixture log")
    os.write(1, b"tool log")
    subprocess.run([sys.executable, "-c", "import os; os.write(2, b'child log')"], check=True)
    return Agent(provider=MockLLMProvider(["ok"]))
"""
    )
    (tmp_path / "cases.jsonl").write_text('{"prompt":"A","expected_output":"ok"}')
    # Close the descriptors before Python starts, as a detached launcher might.
    launcher = """
import os, sys
os.close(2)
if sys.argv[1] == "True":
    os.close(0)
os.execv(sys.executable, sys.argv[2:])
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            launcher,
            str(close_stdin),
            *eval_command,
            "fixture:make",
            "cases.jsonl",
        ],
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["passed"] == 1


def test_exit_in_agent_run_is_a_failed_case(run_eval, monkeypatch):
    class ExitingAgent(Agent):
        async def run(self, prompt, **kwargs):
            raise SystemExit(0)

    agent = ExitingAgent(provider=MockLLMProvider())
    monkeypatch.setattr(sys.modules[__name__], "make_agent", lambda: agent)
    code, captured = run_eval('{"prompt":"A","expected_tools":[]}')
    assert code == 1 and captured.err == ""
    result = json.loads(captured.out)["results"][0]
    assert result["error"] == "SystemExit" and not result["passed"]


def test_exit_in_handler_fails_only_that_case(tmp_path, eval_command):
    # Use a subprocess so an escaping SystemExit cannot terminate or hang pytest.
    (tmp_path / "fixture.py").write_text(
        """from slowfw import Agent, LLMResponse, MockLLMProvider, ToolCall

def stop() -> str:
    raise SystemExit("secret_password")

def respond(messages, tools):
    if messages[-1].content == "exit":
        raise SystemExit(0)
    if messages[-1].content == "tool":
        return LLMResponse(tool_calls=[ToolCall(id="1", name="stop")])
    return "ok"

def make():
    return Agent(provider=MockLLMProvider(handler=respond), tools=[stop])
"""
    )
    (tmp_path / "cases.jsonl").write_text(
        '{"prompt":"exit","expected_output":"ok"}\n'
        '{"prompt":"tool","expected_tools":["stop"]}\n'
        '{"prompt":"next","expected_output":"ok"}'
    )
    proc = subprocess.run(
        [*eval_command, "fixture:make", "cases.jsonl"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert proc.returncode == 1
    assert proc.stderr == ""
    provider, tool, following = json.loads(proc.stdout)["results"]
    for failed in (provider, tool):
        assert failed["status"] == "error" and failed["error"] == "SystemExit"
        assert not failed["passed"]
    assert following["passed"]


@pytest.mark.parametrize("reuse", ["agent", "provider"])
def test_rejects_reuse_across_nonconsecutive_cases(run_eval, monkeypatch, reuse):
    first, second = make_agent(), make_agent()

    def agents():
        yield first
        yield second
        if reuse == "agent":
            first.provider = MockLLMProvider(["ok"])
            yield first
        else:
            yield Agent(provider=first.provider)

    monkeypatch.setattr(sys.modules[__name__], "make_agent", Mock(side_effect=agents()))
    code, captured = run_eval('{"prompt":"A","expected_tools":["lookup"]}\n' * 3)
    assert code == 2
    assert "cases.jsonl:3:" in captured.err
    assert "fresh Agent" in captured.err


def test_many_fresh_agents_are_accepted(run_eval):
    code, captured = run_eval('{"prompt":"A","expected_tools":["lookup"]}\n' * 50)
    assert code == 0
    assert json.loads(captured.out)["passed"] == 50


@dataclass
class Labels:
    values: set[str]
    frozen: frozenset[str]
    ordered: list[int]


@pytest.mark.parametrize("values", [["red", "green", "blue"], ["blue", "green", "red"]])
def test_nested_sets_have_stable_order(run_eval, monkeypatch, values):
    reply = json.dumps({"values": values, "frozen": values, "ordered": [2, 1]})
    agent = Agent(provider=MockLLMProvider([reply]), output_type=Labels)
    monkeypatch.setattr(sys.modules[__name__], "make_agent", lambda: agent)
    labels = ["blue", "green", "red"]
    expected = {"values": labels, "frozen": labels, "ordered": [2, 1]}
    code, captured = run_eval(json.dumps({"prompt": "A", "expected_output": expected}))
    assert code == 0
    assert json.loads(captured.out)["passed"] == 1


@dataclass
class Counts:
    values: dict[int | str, int]


def test_mixed_keys_match_json_object_names(run_eval, monkeypatch):
    agent = Agent(provider=MockLLMProvider(['{"values":{"1":1,"a":2}}']), output_type=Counts)
    monkeypatch.setattr(sys.modules[__name__], "make_agent", lambda: agent)
    code, captured = run_eval('{"prompt":"A","expected_output":{"values":{"a":2,"1":1}}}')
    assert code == 0
    assert json.loads(captured.out)["passed"] == 1


def test_json_key_conversion_preserves_distinct_names():
    assert json.loads(_json({True: 1, "1": 2, None: 3})) == {"true": 1, "1": 2, "null": 3}
    with pytest.raises(ValueError):
        _json({1: "first", "1": "second"})
    with pytest.raises(TypeError):
        _json({(1, 2): "unsupported"})


def test_nested_frozensets_convert_each_element_once():
    item = Mock()
    item.model_dump.return_value = "value"
    value, expected = item, "value"
    for _ in range(10):
        value, expected = frozenset([value]), [expected]
    assert json.loads(_json(value)) == expected
    item.model_dump.assert_called_once()


def test_model_sets_fail_only_when_comparing_output(run_eval, monkeypatch):
    pydantic = pytest.importorskip("pydantic")

    class Scores(pydantic.BaseModel):
        values: set[int]

    def make():
        return Agent(provider=MockLLMProvider(['{"values":[2,10]}']), output_type=Scores)

    monkeypatch.setattr(sys.modules[__name__], "make_agent", make)
    code, captured = run_eval(
        '{"prompt":"A","expected_output":{"values":[10,2]}}\n'
        '{"prompt":"B","expected_output":{"values":[2,10]}}\n'
        '{"prompt":"C","expected_tools":[]}'
    )
    assert code == 1
    first, second, tools_only = json.loads(captured.out)["results"]
    for result in (first, second):
        assert result["status"] == "completed" and not result["checks"]["output"]
        assert "ordered lists" in result["hint"]
    assert tools_only["passed"]


def test_model_sets_in_nested_containers():
    pydantic = pytest.importorskip("pydantic")

    class Color(str, Enum):
        RED = "red"

    @dataclass(slots=True)
    class Group:
        values: list[int] | set[int]

    class Extras(pydantic.BaseModel, extra="allow"):
        pass

    group = pydantic.RootModel[Group]
    assert json.loads(_json(group(Group([3, 1])))) == {"values": [3, 1]}
    inner = pydantic.RootModel[set[int]]
    for model in (
        pydantic.RootModel[inner](inner({2, 10})),
        pydantic.RootModel[dict[Color, frozenset[int]]]({"red": [2, 10]}),
        group(Group({2, 10})),
        pydantic.RootModel[deque[set[int]]](deque([{2, 10}])),
        Extras(values={2, 10}),
    ):
        with pytest.raises(ValueError, match="ordered lists"):
            _json(model)


def test_custom_serializer_cannot_transfer_set_order_to_a_list():
    pydantic = pytest.importorskip("pydantic")

    class Pair(pydantic.BaseModel):
        pair: tuple[list[int], list[int] | set[int]]

        @pydantic.field_serializer("pair", when_used="json")
        def reverse(self, values):
            return [list(values[1]), values[0]]

    ordered = Pair(pair=([3, 1], [10, 2]))
    assert json.loads(_json(ordered)) == {"pair": [[10, 2], [3, 1]]}
    with pytest.raises(ValueError, match="ordered lists"):
        _json(Pair(pair=([3, 1], {2, 10})))


def test_model_json_conversions_preserve_array_order(run_eval, monkeypatch):
    pydantic = pytest.importorskip("pydantic")

    class Metrics(pydantic.BaseModel):
        duration: timedelta
        cost: Decimal
        groups: list[list[int]]
        order: list[int]

    expected = {
        "duration": "P3DT12H30M5S",
        "cost": "3.50",
        "groups": [[10, 2]],
        "order": [2, 10],
    }
    reply = json.dumps(expected)

    def make():
        return Agent(provider=MockLLMProvider([reply]), output_type=Metrics)

    monkeypatch.setattr(sys.modules[__name__], "make_agent", make)
    cases = [expected, {**expected, "cost": 3.5}, {**expected, "order": [10, 2]}]
    code, captured = run_eval(
        "\n".join(json.dumps({"prompt": "A", "expected_output": case}) for case in cases)
    )
    assert code == 1
    assert [r["passed"] for r in json.loads(captured.out)["results"]] == [True, False, False]


def test_model_root_preserves_json_serializers_and_aliases():
    pydantic = pytest.importorskip("pydantic")

    class Record(pydantic.BaseModel):
        model_config = pydantic.ConfigDict(serialize_by_alias=True)
        groups: dict[int, list[int]] = pydantic.Field(serialization_alias="teams")
        order: list[int]

        @pydantic.field_serializer("order", when_used="json")
        def first_only(self, values):
            return values[:1]

    record = Record(groups={1: [2, 10]}, order=[2, 1])
    batch = pydantic.RootModel[list[Record]]([record])
    key = "teams" if "teams" in record.model_dump(mode="json") else "groups"
    assert json.loads(_json(batch)) == [{key: {"1": [2, 10]}, "order": [2]}]


def test_model_cannot_silently_drop_a_colliding_key():
    pydantic = pytest.importorskip("pydantic")

    class Color(Enum):
        RED = "red"

    scores = pydantic.RootModel[dict]
    for key, name in ((1, "1"), (Color.RED, "red"), ((1, 2), "1,2")):
        with pytest.raises(ValueError, match="duplicate JSON object key"):
            _json(scores({key: 100, name: 0}))
    distinct = scores({Color.RED: 100, "Color.RED": 0})
    assert json.loads(_json(distinct)) == {"red": 100, "Color.RED": 0}


def test_recursion_limit_in_dataset(run_eval, monkeypatch):
    monkeypatch.setattr("slowfw._eval.json.loads", Mock(side_effect=RecursionError))
    code, captured = run_eval('{"prompt":"A","expected_tools":[]}')
    assert code == 2
    assert "cases.jsonl:1:" in captured.err


def test_recursion_limit_in_output(run_eval, monkeypatch):
    monkeypatch.setattr("slowfw._eval._default_json", Mock(side_effect=RecursionError))
    code, captured = run_eval('{"prompt":"A","expected_output":{}}')
    assert code == 1
    assert json.loads(captured.out)["results"][0]["checks"] == {"output": False}


def test_serializer_exit_cannot_skip_the_report(run_eval, monkeypatch):
    monkeypatch.setattr("slowfw._eval._default_json", Mock(side_effect=SystemExit(0)))
    code, captured = run_eval('{"prompt":"A","expected_output":{}}')
    assert code == 1
    assert not json.loads(captured.out)["results"][0]["passed"]


def test_invalid_later_case_prevents_all_execution(run_eval, monkeypatch):
    factory = Mock(side_effect=make_agent)
    monkeypatch.setattr(sys.modules[__name__], "make_agent", factory)
    code, captured = run_eval('{"prompt":"A","expected_tools":[]}\n\n{"prompt":"B"}')
    assert code == 2
    assert "cases.jsonl:3:" in captured.err
    factory.assert_not_called()


@pytest.mark.parametrize(
    "timeout", [0, -1, float("nan"), float("inf"), True, "30", pytest.param(10**400, id="overflow")]
)
def test_rejects_invalid_timeout(run_eval, monkeypatch, timeout):
    agent = make_agent()
    agent.timeout_seconds = timeout
    monkeypatch.setattr(sys.modules[__name__], "make_agent", lambda: agent)
    code, captured = run_eval('{"prompt":"A","expected_tools":[]}')
    assert code == 2
    assert "timeout_seconds" in captured.err
    assert not agent.provider.calls


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_invalid_cli_timeout(run_eval, value):
    code, captured = run_eval('{"prompt":"A","expected_tools":[]}', "--timeout", value)
    assert code == 2 and captured.out == ""
    assert "--timeout must be a positive finite number" in captured.err


@pytest.mark.parametrize(("args", "expected"), [((), 30.0), (("--timeout", "2.5"), 2.5)])
def test_default_timeout_and_fixture_override(run_eval, monkeypatch, args, expected):
    async def wait_for_cancel(step):
        await asyncio.sleep(1)

    first, second = make_agent(), make_agent()
    first.timeout_seconds = 0.01
    first.on_step = wait_for_cancel
    monkeypatch.setattr(sys.modules[__name__], "make_agent", Mock(side_effect=[first, second]))
    code, captured = run_eval('{"prompt":"A","expected_tools":["lookup"]}\n' * 2, *args)
    assert code == 1
    failed, passed = json.loads(captured.out)["results"]
    assert failed["status"] == "error" and not failed["passed"]
    assert passed["passed"]
    assert first.timeout_seconds == 0.01
    assert second.timeout_seconds == expected


def test_sample_runs_from_the_command_line(eval_command):
    example = Path(__file__).resolve().parents[2] / "examples" / "ai-agent-mcp"
    command = [*eval_command, "eval_agent:make_agent", "cases.jsonl"]
    first = subprocess.check_output(command, cwd=example, text=True)
    assert first == subprocess.check_output(command, cwd=example, text=True)
    report = json.loads(first)
    assert report["passed"] == report["total"] == 2
    assert [case["tools"] for case in report["results"]] == [["lookup_ticket"], []]
