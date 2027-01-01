from __future__ import annotations

import types

import slowfw.__main__ as cli
from slowfw import SlowAPI


def test_graph_node_ids_are_unique_for_colliding_paths(monkeypatch, capsys) -> None:
    app = SlowAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/a-b")
    def get_a_dash_b() -> dict:
        return {}

    @app.get("/a_b")
    def get_a_underscore_b() -> dict:
        return {}

    monkeypatch.setattr(cli, "_load_app", lambda spec: app)
    rc = cli._cmd_graph(types.SimpleNamespace(app="demo:app"))
    assert rc == 0

    out = capsys.readouterr().out
    ids = [line.strip().split("[", 1)[0] for line in out.splitlines() if line.startswith("    n_")]
    assert len(ids) == len(set(ids))
    assert "GET /a-b" in out
    assert "GET /a_b" in out


def test_graph_escapes_double_quotes_in_labels(monkeypatch, capsys) -> None:
    app = SlowAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get('/a"b')
    def get_a_double_quote_b() -> dict:
        return {}

    @app.get("/a'b")
    def get_a_single_quote_b() -> dict:
        return {}

    monkeypatch.setattr(cli, "_load_app", lambda spec: app)
    rc = cli._cmd_graph(types.SimpleNamespace(app="demo:app"))
    assert rc == 0

    out = capsys.readouterr().out
    assert 'GET /a#quot;b' in out
    assert "GET /a'b" in out


def test_graph_escapes_literal_hashes_and_brackets_in_labels(monkeypatch, capsys) -> None:
    app = SlowAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get('/a"b')
    def get_a_double_quote_b() -> dict:
        return {}

    @app.get("/a#quot;b")
    def get_a_literal_hash_b() -> dict:
        return {}

    @app.get("/a<br>b")
    def get_a_bracket_b() -> dict:
        return {}

    monkeypatch.setattr(cli, "_load_app", lambda spec: app)
    rc = cli._cmd_graph(types.SimpleNamespace(app="demo:app"))
    assert rc == 0

    out = capsys.readouterr().out
    assert 'GET /a#quot;b' in out
    assert "GET /a#35;quot;b" in out
    assert "GET /a#lt;br#gt;b" in out
