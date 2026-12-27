# Command line

```bash
python -m slowfw <command>      # always available
slowfw <command>                # after installation, via the entry point
```

## `run`

Start a server.

```bash
slowfw run main:app --reload
slowfw run main:app --host 0.0.0.0 --port 8080 --workers 4 --json-logs
slowfw run main:app --server gunicorn
```

| Option | Default | Notes |
| --- | --- | --- |
| `app` | — | `module:attribute`; bare `module` means `module:app` |
| `--host` | `127.0.0.1` | Use `0.0.0.0` in a container |
| `--port` | `8000` | |
| `--server` | `auto` | `auto`, `uvicorn`, `gunicorn`, `wsgiref` |
| `--reload` | off | Development only |
| `--workers` | `1` | |
| `--log-level` | `info` | |
| `--json-logs` | off | One JSON object per line |

`auto` prefers uvicorn, then gunicorn, then the standard library's `wsgiref`
(with a warning that it is single-threaded). That fallback is why `app.run()`
works in a virtualenv with nothing but SlowAPI installed.

## `routes`

Print the route table. The fastest way to answer "why is this 404".

```bash
$ slowfw routes main:app
METHOD   PATH                  NAME
--------------------------------------------
DELETE   /tasks/{task_id}      delete_task
GET      /health               health
GET      /tasks                list_tasks
GET      /tasks/{task_id}      get_task
PATCH    /tasks/{task_id}      update_task
POST     /tasks                create_task

6 route(s)
```

`--json` emits machine-readable output, which is useful for asserting in CI
that a route was not removed by accident.

## `check`

Analyse every route without starting a server.

```bash
slowfw check main:app
```

```
OK    14 route(s) validated
```

This resolves every handler signature, every `Depends` chain, every guard,
interceptor and pipe, and every provider a handler injects. A problem is
reported with the route and handler that owns it:

```
FAIL  2 route(s) failed validation:
  GET /reports/{id} (get_report): Could not resolve type hints for 'get_report':
    name 'ReportService' is not defined. Check for forward references to names
    that are not importable at runtime.
  POST /items (create_item): Parameter 'body' declares Body() inside Annotated[...]
    and Query() as its default. Pick one.
```

Every broken route is listed, not just the first — fixing one typo only to meet
the next one on the following run is a poor use of a deploy cycle.

Run it in CI next to the linter. The same analysis runs automatically at
startup, so a broken route already fails the process rather than the first
request; `check` moves the discovery earlier still, to a red build.

```yaml
- run: slowfw check main:app
```

Exit code `1` on failure, `0` on success.

## `eval`

Run an agent against a set of prompts and check its tool calls and final
answers. Try the offline example from the repository root.

```bash
cd examples/ai-agent-mcp
slowfw eval eval_agent:make_agent cases.jsonl --threshold 1 --timeout 10
```

The first argument points to a synchronous, zero-argument factory. Return a
fresh `Agent` with a new `MockLLMProvider` on each call so one case cannot
consume another's scripted responses. The runner executes the fixture and its
tools as Python code. Use trusted, self-contained tools that need neither a
dependency injection container nor an HTTP request context. The runner rejects
reused agents and providers.

`--timeout` sets the default timeout in seconds per agent run (30 by default).
An explicit `Agent(timeout_seconds=...)` takes precedence. Both values must
be positive and finite. Async cancellation cannot interrupt blocking Python
code or stop an existing worker thread. Avoid blocking I/O in fixtures and
set a CI job timeout if you need a hard limit.

The runner validates the entire dataset before calling the factory. Each
non-blank line of the UTF-8 file contains a JSON object with a non-empty
`prompt` string and at least one expectation.

```jsonl
{"prompt":"T-101","expected_tools":["lookup_ticket"],"expected_output":{"ticket_id":"T-101","status":"open"}}
{"prompt":"Check my ticket","expected_tools":[]}
```

- `expected_tools` checks the exact sequence of tool names across all steps,
  including repeats. Use `[]` to require zero calls. Omit the field to skip this check.
- `expected_output` checks the whole parsed answer as JSON. Object key order
  is ignored. Array order and JSON representations such as `true` and `1` matter.
  For a plain text agent, supply a string. For Python sets and frozen sets,
  supply an array sorted by each element's JSON encoding. If two keys map
  to the same JSON name, the output check fails.

For Pydantic models, match the model's JSON representation, including custom
serializers and the formatting of decimals and durations. Use ordered lists
for collection fields. A serializer can rearrange fields, so the runner
cannot reliably tell which arrays came from sets. A set or frozen set in a
model field fails the output check and adds a `hint` to the result.
Cases that check only tool calls skip output comparison.

A case passes when the run completes, all tools succeed and every specified
check passes. The command writes one JSON report to stdout. Use `results` to
locate a failing line and inspect its `status`, tool calls and individual
`checks`. The report omits raw prompts and answers. Fixture prints and output
from subprocesses that inherit stdout go to stderr. If the launcher closes
stderr, the runner discards diagnostics and still writes the report to stdout.
Native libraries that buffer stdout must flush it before the tool returns
or write diagnostics to stderr. A delayed flush can corrupt the JSON report.
Keep sensitive data out of fixture logs.

During evaluation, each `on_step` callback receives a copy so redacting a step cannot
change the tool names or hide a failure. For `InvalidToolArguments`, check
that `ToolCall.arguments` contains JSON-compatible values. For `StepCopyError`,
check that the step, including its tool arguments, supports `deepcopy`.
The runner skips the hook if copying fails. A failed copy or a cancellation
from a tool or hook fails only the current case.

Tool history only includes steps returned by the agent. If a provider or hook
raises an unhandled exception, the report omits partial tool history. A timeout
can also leave the history empty. If a step exceeds the
tool-call limit, the report can omit calls from that step.

`pass_rate` is the fraction of cases that pass. The command exits with `0` if
this rate meets or exceeds `--threshold` (default `1.0`), or `1` if it falls
below. An invalid fixture, empty or malformed dataset, or threshold outside
`[0, 1]` gives exit code `2` and a diagnostic on stderr.

## `openapi`

Dump the generated schema.

```bash
slowfw openapi main:app                      # to stdout
slowfw openapi main:app -o openapi.json      # to a file
```

Commit the output and diff it in CI to catch unintended API changes:

```bash
slowfw openapi main:app -o /tmp/current.json
diff <(jq -S . openapi.json) <(jq -S . /tmp/current.json)
```

## `secret`

Generate a cryptographically strong key for `SECRET_KEY`.

```bash
$ slowfw secret
kPvNc7xQ2mYbF8dR3wLzJ5nT1hA6sE9uG4iO0pXvC2kM7bN3

$ slowfw secret --bytes 64
```

Uses `secrets.token_urlsafe`. Never reuse a key between environments, and never
commit one.

## `new`

Scaffold a project that is deployable on day one.

```bash
slowfw new my-service
slowfw new my-service --template modular
```

Templates: `api` (default), `modular`, `fullstack`.

Generated:

```
my-service/
├── main.py             # a health endpoint and one route
├── tests/test_main.py  # runs on both protocols
├── requirements.txt
├── Dockerfile          # multi-stage, non-root, health-checked
├── .env.example
└── .gitignore
```

Every file exists because leaving it out is a decision someone would otherwise
have to make under time pressure.

## Exit codes

`0` success, `1` failure, `2` bad arguments. Import failures print the module
that could not be imported rather than a bare traceback.
