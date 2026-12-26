"""Opt-in Prometheus text-format metrics middleware."""

from __future__ import annotations

import time
import typing as t
from collections import deque

from ..exceptions import HTTPException
from ..response import Response
from .base import Middleware


def _escape_label_value(value: object) -> str:
    """Escape a label value for the Prometheus text exposition format."""
    text = str(value)
    text = text.replace("\\", "\\\\")
    text = text.replace("\n", "\\n")
    text = text.replace('"', '\\"')
    return text


class PrometheusMetricsMiddleware(Middleware):
    """Collect request counts and latency; expose via ``/metrics``.

    Zero dependencies: renders Prometheus text format manually.
    """

    def __init__(self) -> None:
        self._counts: dict[tuple[str, str, str], int] = {}
        self._latencies: dict[tuple[str, str], deque[float]] = {}
        self._lock = __import__("threading").Lock()

    def dispatch(self, request: t.Any, response: t.Any, call_next: t.Callable[[], t.Any]) -> t.Any:
        start = time.perf_counter()
        status = 200
        try:
            result = call_next()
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
            route = getattr(request, "path", None)
            if route is None:
                url = getattr(request, "url", None)
                if isinstance(url, dict):
                    route = url.get("path", "unknown")
                else:
                    route = getattr(url, "path", "unknown") or "unknown"
            method = getattr(request, "method", "UNKNOWN")
            with self._lock:
                key = (method, route, str(status))
                self._counts[key] = self._counts.get(key, 0) + 1
                lat_key = (method, route)
                self._latencies.setdefault(lat_key, deque(maxlen=1024)).append(duration)

    def render(self) -> str:
        lines: list[str] = []
        lines.append("# HELP http_requests_total Total HTTP requests.")
        lines.append("# TYPE http_requests_total counter")
        with self._lock:
            for (method, route, status), count in sorted(self._counts.items()):
                lines.append(
                    f'http_requests_total{{method="{_escape_label_value(method)}",route="{_escape_label_value(route)}",status="{_escape_label_value(status)}"}} {count}'
                )
            _BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
            lines.append("# HELP http_request_duration_seconds Request latency.")
            lines.append("# TYPE http_request_duration_seconds histogram")
            for (method, route), durations in sorted(self._latencies.items()):
                total = sum(durations)
                cnt = len(durations)
                for b in _BUCKETS:
                    bc = sum(1 for d in durations if d <= b)
                    lines.append(
                        f'http_request_duration_seconds_bucket{{method="{_escape_label_value(method)}",route="{_escape_label_value(route)}",le="{b}"}} {bc}'
                    )
                lines.append(
                    f'http_request_duration_seconds_bucket{{method="{_escape_label_value(method)}",route="{_escape_label_value(route)}",le="+Inf"}} {cnt}'
                )
                lines.append(
                    f'http_request_duration_seconds_sum{{method="{_escape_label_value(method)}",route="{_escape_label_value(route)}"}} {total:.6f}'
                )
                lines.append(
                    f'http_request_duration_seconds_count{{method="{_escape_label_value(method)}",route="{_escape_label_value(route)}"}} {cnt}'
                )
        return "\n".join(lines) + "\n"
