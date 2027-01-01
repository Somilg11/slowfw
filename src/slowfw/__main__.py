"""``python -m slowfw`` -- run, inspect, and document an application.

Commands:

``run``       start a development or production server
``routes``    print the route table
``openapi``   dump the generated schema to stdout or a file
``secret``    generate a cryptographically strong ``SECRET_KEY``
``new``       scaffold a project that is ready to deploy
``eval``      run deterministic agent evaluation cases
"""

from __future__ import annotations

import argparse
import errno
import importlib
import json
import os
import secrets
import sys
import typing as t
from contextlib import ExitStack, redirect_stderr, redirect_stdout

from ._version import __version__


def _load_app(target: str) -> t.Any:
    """Import ``module:attribute`` and return the application object."""
    if ":" not in target:
        target = f"{target}:app"
    module_name, _, attribute = target.partition(":")
    sys.path.insert(0, os.getcwd())
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Cannot import {module_name!r}: {exc}") from None
    try:
        return getattr(module, attribute)
    except AttributeError:
        raise SystemExit(f"{module_name!r} has no attribute {attribute!r}") from None


def _cmd_run(args: argparse.Namespace) -> int:
    from .logging import configure_logging
    from .server import run

    configure_logging(args.log_level.upper(), json_output=args.json_logs)
    app = _load_app(args.app)
    run(
        app,
        host=args.host,
        port=args.port,
        server=args.server,
        reload=args.reload,
        workers=args.workers,
        log_level=args.log_level,
        app_path=args.app if ":" in args.app else f"{args.app}:app",
    )
    return 0


def _cmd_routes(args: argparse.Namespace) -> int:
    app = _load_app(args.app)
    routes = sorted(app.routes, key=lambda r: (r.path, r.method))
    if args.json:
        print(
            json.dumps(
                [
                    {
                        "method": r.method,
                        "path": r.path,
                        "name": r.name,
                        "tags": list(r.tags),
                        "deprecated": r.deprecated,
                    }
                    for r in routes
                ],
                indent=2,
            )
        )
        return 0

    width = max((len(r.path) for r in routes), default=4)
    print(f"{'METHOD':<8} {'PATH':<{width}}  NAME")
    print("-" * (10 + width + 20))
    for route in routes:
        flag = "  (deprecated)" if route.deprecated else ""
        print(f"{route.method:<8} {route.path:<{width}}  {route.name}{flag}")
    print(f"\n{len(routes)} route(s)")
    return 0


def _cmd_openapi(args: argparse.Namespace) -> int:
    app = _load_app(args.app)
    document = json.dumps(app.openapi(), indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fp:
            fp.write(document + "\n")
        print(f"wrote {args.output}")
    else:
        print(document)
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    """Analyse every route without starting a server.

    Belongs in CI next to the linter: it catches an unresolvable dependency or
    a contradictory parameter marker at build time, where the cost is a red
    check, rather than at deploy time, where the cost is a rollback.
    """
    from .exceptions import ConfigurationError

    app = _load_app(args.app)
    try:
        app.check()
    except ConfigurationError as exc:
        print(f"FAIL  {exc}", file=sys.stderr)
        return 1
    print(f"OK    {len(app.router.routes)} route(s) validated")
    return 0


def _cmd_secret(args: argparse.Namespace) -> int:
    print(secrets.token_urlsafe(args.bytes))
    return 0


def _cmd_new(args: argparse.Namespace) -> int:
    from .scaffold import scaffold

    scaffold(args.name, template=args.template, force=args.force)
    return 0


def _cmd_tools(args: argparse.Namespace) -> int:
    """Export all MCP/AI tool schemas registered on an application."""
    app = _load_app(args.app)
    mcp = getattr(app, "_mcp", None)
    if mcp is None:
        print("[]")
        return 0
    fmt = args.format
    if fmt == "openai":
        payload = mcp.tools.to_openai_schemas()
    elif fmt == "anthropic":
        payload = mcp.tools.to_anthropic_schemas()
    elif fmt == "gemini":
        payload = mcp.tools.to_gemini_schemas()
    else:
        payload = mcp.tools.to_mcp_schemas()
    print(json.dumps(payload, indent=2))
    return 0


def _redirect_eval_output(stack: ExitStack) -> None:
    # Reserve fd 2 before dup(1) can reuse it when the launcher closed stderr.
    try:
        os.fstat(2)
    except OSError as exc:
        if exc.errno != errno.EBADF:
            raise
        sink = stack.enter_context(open(os.devnull, "w"))
        if sink.fileno() != 2:  # stdin may also have been closed
            os.dup2(sink.fileno(), 2)
            stack.callback(os.close, 2)
        else:
            # Unlike dup2, open creates a non-inheritable descriptor.
            os.set_inheritable(2, True)
        stack.enter_context(redirect_stderr(sink))

    # Child processes inherit fd 1 independently of Python's sys.stdout.
    # Flush buffered writes on both sides of the swap.
    sys.stdout.flush()
    inheritable = os.get_inheritable(1)
    saved_stdout = os.dup(1)
    stack.callback(os.close, saved_stdout)
    os.dup2(2, 1)
    stack.callback(os.dup2, saved_stdout, 1, inheritable=inheritable)
    stack.callback(sys.stdout.flush)
    stack.enter_context(redirect_stdout(sys.stderr))


def _cmd_eval(args: argparse.Namespace) -> int:
    import asyncio
    import math

    from ._eval import run_eval
    from .exceptions import ConfigurationError

    with ExitStack() as stack:
        _redirect_eval_output(stack)
        if not 0 <= args.threshold <= 1:
            print("--threshold must be between 0 and 1", file=sys.stderr)
            return 2
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            print("--timeout must be a positive finite number", file=sys.stderr)
            return 2
        try:
            factory = _load_app(args.fixture)
        except (Exception, SystemExit, asyncio.CancelledError) as exc:
            print(
                f"slowfw eval: check fixture {args.fixture!r} ({type(exc).__name__})",
                file=sys.stderr,
            )
            return 2
        try:
            report = run_eval(factory, args.dataset, args.threshold, timeout=args.timeout)
        except (ConfigurationError, OSError, UnicodeError) as exc:
            print(f"slowfw eval: {exc}", file=sys.stderr)
            return 2
    print(json.dumps(report))
    return 0 if report["pass_rate"] >= args.threshold else 1


def _cmd_mcp(args: argparse.Namespace) -> int:
    """Run an application's MCP server over STDIO or Streamable HTTP."""
    from .mcp import MCPServer

    target = _load_app(args.app)
    mcp = target if isinstance(target, MCPServer) else getattr(target, "_mcp", None)
    if mcp is None:
        raise SystemExit(
            f"{args.app!r} has no MCP server. Decorate a tool with @app.tool() "
            "or call app.mount_mcp(MCPServer(...))."
        )
    if args.transport == "stdio":
        mcp.run_stdio()
        return 0
    if isinstance(target, MCPServer):
        from .app import SlowAPI

        host_app = SlowAPI(title=target.name, version=target.version)
        host_app.mount_mcp(target, path=args.mcp_path)
    else:
        host_app = target
        if not getattr(host_app, "_mcp_mounted", False):
            host_app.mount_mcp(mcp, path=args.mcp_path)
    from .server import run

    run(host_app, host=args.host, port=args.port, server=args.server)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="slowfw", description=__doc__)
    parser.add_argument("--version", action="version", version=f"slowfw {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="start a server")
    run_parser.add_argument("app", help="module:attribute, e.g. main:app")
    run_parser.add_argument("--host", default="127.0.0.1")
    run_parser.add_argument("--port", type=int, default=8000)
    run_parser.add_argument(
        "--server", default="auto", choices=["auto", "uvicorn", "gunicorn", "wsgiref"]
    )
    run_parser.add_argument("--reload", action="store_true")
    run_parser.add_argument("--workers", type=int, default=1)
    run_parser.add_argument("--log-level", default="info")
    run_parser.add_argument("--json-logs", action="store_true")
    run_parser.set_defaults(func=_cmd_run)

    routes_parser = sub.add_parser("routes", help="list the route table")
    routes_parser.add_argument("app")
    routes_parser.add_argument("--json", action="store_true")
    routes_parser.set_defaults(func=_cmd_routes)

    openapi_parser = sub.add_parser("openapi", help="print the OpenAPI document")
    openapi_parser.add_argument("app")
    openapi_parser.add_argument("-o", "--output")
    openapi_parser.set_defaults(func=_cmd_openapi)

    check_parser = sub.add_parser("check", help="validate every route without serving")
    check_parser.add_argument("app")
    check_parser.set_defaults(func=_cmd_check)

    secret_parser = sub.add_parser("secret", help="generate a SECRET_KEY")
    secret_parser.add_argument("--bytes", type=int, default=48)
    secret_parser.set_defaults(func=_cmd_secret)

    new_parser = sub.add_parser("new", help="scaffold a new project")
    new_parser.add_argument("name")
    new_parser.add_argument(
        "--template", default="api", choices=["api", "modular", "fullstack", "ai", "mcp"]
    )
    new_parser.add_argument("--force", action="store_true")
    new_parser.set_defaults(func=_cmd_new)

    tools_parser = sub.add_parser("tools", help="print registered AI/MCP tool schemas")
    tools_parser.add_argument("app")
    tools_parser.add_argument(
        "--format", default="mcp", choices=["mcp", "openai", "anthropic", "gemini"]
    )
    tools_parser.set_defaults(func=_cmd_tools)

    eval_parser = sub.add_parser("eval", help="run deterministic agent evaluation cases")
    eval_parser.add_argument("fixture", help="zero-argument agent factory, e.g. fixture:make_agent")
    eval_parser.add_argument("dataset", help="path to a JSONL file of evaluation cases")
    eval_parser.add_argument(
        "--threshold", type=float, default=1.0, help="minimum pass rate from 0 to 1 (default: 1)"
    )
    eval_parser.add_argument(
        "--timeout", type=float, default=30.0, help="maximum seconds per case (default: 30)"
    )
    eval_parser.set_defaults(func=_cmd_eval)

    mcp_parser = sub.add_parser("mcp", help="run an MCP server over stdio or HTTP")
    mcp_parser.add_argument("app")
    mcp_parser.add_argument("--transport", default="stdio", choices=["stdio", "http"])
    mcp_parser.add_argument("--mcp-path", default="/mcp")
    mcp_parser.add_argument("--host", default="127.0.0.1")
    mcp_parser.add_argument("--port", type=int, default=8000)
    mcp_parser.add_argument(
        "--server", default="auto", choices=["auto", "uvicorn", "gunicorn", "wsgiref"]
    )
    mcp_parser.set_defaults(func=_cmd_mcp)

    return parser


def main(argv: t.Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
