"""Regression tests for production hardening fixes across core middleware & parsers."""

from __future__ import annotations

import os
from pathlib import Path

from slowfw import HealthCheck, Response, SlowAPI, UploadFile
from slowfw.concurrency import _LoopThread, shutdown_loop_thread
from slowfw.formparsers import parse_multipart
from slowfw.middleware import (
    AccessLogMiddleware,
    CORSMiddleware,
    GZipMiddleware,
    ProxyHeadersMiddleware,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    SessionMiddleware,
    TrustedHostMiddleware,
)
from slowfw.middleware.ratelimit import MemoryRateLimitStore
from slowfw.openapi import redoc_html, swagger_html
from slowfw.params import File
from slowfw.static import StaticFiles
from slowfw.testing import TestClient


def test_multipart_preserves_binary_lf_bytes() -> None:
    """Binary payloads containing bare LF must never be rewritten to CRLF."""
    binary = b"\x89PNG\r\n\x1a\n\x00\x00\n\x01\x02\nhello\n"
    raw = (
        b"--B\r\n"
        b'Content-Disposition: form-data; name="file"; filename="img.png"\r\n'
        b"Content-Type: image/png\r\n\r\n" + binary + b"\r\n--B--\r\n"
    )
    form = parse_multipart(raw, "B")
    upload = form["file"]
    assert isinstance(upload, UploadFile)
    try:
        assert upload.read_sync() == binary
    finally:
        import asyncio

        asyncio.run(form.close())


def test_multipart_upload_route_preserves_binary(make_client) -> None:
    app = SlowAPI()

    @app.post("/upload")
    async def upload(document: UploadFile = File(...)) -> dict:
        data = await document.read()
        return {"hex": data.hex()}

    binary = b"\x89PNG\n\x00\n\x0d\x0a\xff"
    resp = make_client(app).post("/upload", files={"document": ("test.png", binary, "image/png")})
    assert resp.status_code == 201
    assert resp.json()["hex"] == binary.hex()


def test_openapi_html_escapes_title_and_url() -> None:
    evil_title = "</title><script>alert(1)</script>"
    evil_url = '/openapi.json"></script><script>alert(2)</script>'
    swagger = swagger_html(evil_url, evil_title)
    redoc = redoc_html(evil_url, evil_title)
    assert "<script>alert(1)</script>" not in swagger
    assert "<script>alert(2)</script>" not in swagger
    assert "<script>alert(1)</script>" not in redoc
    assert "<script>alert(2)</script>" not in redoc
    assert "&lt;/title&gt;" in swagger


def test_builtin_middlewares_preserve_loop_free_wsgi_fast_path() -> None:
    """Installing standard production middleware must not force an event loop."""
    shutdown_loop_thread()
    app = SlowAPI()
    app.use(
        SecurityHeadersMiddleware(),
        CORSMiddleware(allow_origins=["https://example.com"]),
        TrustedHostMiddleware(allowed_hosts=["testserver"]),
        ProxyHeadersMiddleware(trusted_hosts=["127.0.0.1"]),
        RateLimitMiddleware(limit=100, window=60),
        GZipMiddleware(minimum_size=500),
        AccessLogMiddleware(),
        SessionMiddleware(secret="s3cr3t", secure=False),
    )

    @app.get("/plain")
    def plain(res: Response) -> Response:
        return res.json({"ok": True})

    client = TestClient(app, protocol="wsgi")
    resp = client.get("/plain")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    assert _LoopThread._instance is None


def test_session_clear_cookie_preserves_domain(make_client) -> None:
    app = SlowAPI()
    app.use(SessionMiddleware(secret="s3cr3t", domain="example.com", secure=False))

    @app.post("/login")
    def login(req, res: Response) -> dict:
        req.state.session["user"] = "alice"
        return {"ok": True}

    @app.post("/logout")
    def logout(req, res: Response) -> dict:
        req.state.session.clear()
        return {"ok": True}

    client = make_client(app)
    r1 = client.post("/login")
    assert "Domain=example.com" in r1.headers.get("set-cookie", "")
    r2 = client.post("/logout")
    set_cookie = r2.headers.get("set-cookie", "")
    assert "Max-Age=0" in set_cookie
    assert "Domain=example.com" in set_cookie


def test_rate_limit_store_enforces_hard_max_keys() -> None:
    store = MemoryRateLimitStore(max_keys=5)
    for i in range(20):
        store.hit(f"ip-{i}", limit=10, window=60.0)
    assert len(store._hits) <= 5


def test_static_files_blocks_intermediate_symlink(tmp_path: Path) -> None:
    root = tmp_path / "public"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("top-secret")
    sub = root / "nested"
    sub.mkdir()
    link = sub / "dirlink"
    os.symlink(outside, link)

    # Even if a symlink sits inside the root pointing to a real file inside root,
    # follow_symlinks=False must refuse symlink traversal segments.
    inner_target = root / "real"
    inner_target.mkdir()
    (inner_target / "file.txt").write_text("ok")
    inner_link = root / "alias"
    os.symlink(inner_target, inner_link)

    static = StaticFiles(root, follow_symlinks=False)
    assert static.resolve("real/file.txt") is not None
    assert static.resolve("alias/file.txt") is None
    assert static.resolve("nested/dirlink/secret.txt") is None


def test_health_check_supports_async_probes_on_both_protocols(make_client) -> None:
    app = SlowAPI()
    health = HealthCheck()

    async def async_db() -> bool:
        return True

    health.add("db", async_db)
    health.install(app)

    client = make_client(app)
    assert client.get("/healthz").status_code == 200
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["checks"]["db"]["status"] == "ok"


def test_attachment_sanitizes_quotes_and_newlines() -> None:
    res = Response().attachment('bad"\r\nX-Injected: yes.txt')
    disposition = res.headers["content-disposition"]
    assert "\r" not in disposition
    assert "\n" not in disposition
    assert 'filename="bad\\"X-Injected: yes.txt"' in disposition
