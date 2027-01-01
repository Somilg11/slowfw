"""Opt-in Prometheus text-format metrics middleware."""

from __future__ import annotations

import threading
import time
import typing as t

from ..exceptions import HTTPException
from ..response import Response
from .base import Middleware

_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
_UNMATCHED = "<unmatched>"


def _escape_label_value(value: object) -> str:
    """Escape a label value for the Prometheus text exposition format."""
    text = str(value)
    text = text.replace("\\", "\\\\")
    text = text.replace("\n", "\\n")
    text = text.replace('"', '\\"')
    return text


def _route_label(request: t.Any) -> str:
    """Return a bounded, identifier-free route label for ``request``.

    Matched requests use the route template (``/users/{id}``), never the raw
    path, so per-user identifiers cannot create unbounded metric series.
    Unmatched requests share a single ``<unmatched>`` series.
    """
    scope = getattr(request, "scope", None)
    route = scope.get("route") if isinstance(scope, dict) else None
    path = getattr(route, "path", None)
    if isinstance(path, str) and path:
        return path
    return _UNMATCHED


class PrometheusMetricsMiddleware(Middleware):
    """Collect request counts and latency; expose via ``/metrics``.

    Zero dependencies: renders Prometheus text format manually.
    """

    def __init__(self) -> None:
        self._counts: dict[tuple[str, str, str], int] = {}
        # (method, route) -> [bucket_counts for _BUCKETS + +Inf, sum, count]
        self._latencies: dict[tuple[str, str], list[t.Any]] = {}
        self._lock = threading.Lock()

    async def dispatch(
        self, request: t.Any, response: t.Any, call_next: t.Callable[[], t.Any]
    ) -> t.Any:
        # Serve /metrics endpoint directly.
        path = getattr(request, "path", None)
        if path is None:
            url = getattr(request, "url", None)
            if isinstance(url, str):
                path = url
            elif url is not None:
                path = getattr(url, "path", None)
        if isinstance(path, str) and path.rstrip("/") == "/metrics":
            response.status_code = 200
            response.set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            response.body = self.render().encode("utf-8")
            return response
        start = time.perf_counter()
        status = 200
        try:
            result = await call_next()
            target = result if isinstance(result, Response) else response
            status = getattr(target, "status_code", status)
            return result
        except HTTPException as exc:
            status = exc.status_code
            raise
        except Exception:
            status = 500
            raise
        finally:
            duration = time.perf_counter() - start
            route = _route_label(request)
            method = getattr(request, "method", "UNKNOWN")
            with self._lock:
                key = (method, route, str(status))
                self._counts[key] = self._counts.get(key, 0) + 1
                lat = self._latencies.get((method, route))
                if lat is None:
                    lat = [[0] * (len(_BUCKETS) + 1), 0.0, 0]
                    self._latencies[(method, route)] = lat
                for index, bound in enumerate(_BUCKETS):
                    if duration <= bound:
                        lat[0][index] += 1
                lat[0][-1] += 1
                lat[1] += duration
                lat[2] += 1

    def render(self) -> str:
        lines: list[str] = []
        lines.append("# HELP http_requests_total Total HTTP requests.")
        lines.append("# TYPE http_requests_total counter")
        with self._lock:
            for (method, route, status), count in sorted(self._counts.items()):
                lines.append(
                    f'http_requests_total{{method="{_escape_label_value(method)}",route="{_escape_label_value(route)}",status="{_escape_label_value(status)}"}} {count}'
                )
            lines.append("# HELP http_request_duration_seconds Request latency.")
            lines.append("# TYPE http_request_duration_seconds histogram")
            for (method, route), (buckets, total, cnt) in sorted(self._latencies.items()):
                escaped_method = _escape_label_value(method)
                escaped_route = _escape_label_value(route)
                for bound, bucket_count in zip(_BUCKETS, buckets, strict=False):
                    lines.append(
                        f'http_request_duration_seconds_bucket{{method="{escaped_method}",route="{escaped_route}",le="{bound}"}} {bucket_count}'
                    )
                lines.append(
                    f'http_request_duration_seconds_bucket{{method="{escaped_method}",route="{escaped_route}",le="+Inf"}} {buckets[-1]}'
                )
                lines.append(
                    f'http_request_duration_seconds_sum{{method="{escaped_method}",route="{escaped_route}"}} {total:.6f}'
                )
                lines.append(
                    f'http_request_duration_seconds_count{{method="{escaped_method}",route="{escaped_route}"}} {cnt}'
                )
        return "\n".join(lines) + "\n"
