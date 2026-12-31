"""Low-cardinality Prometheus text exposition (v0.0.4) counters, histograms, and HTTP middleware."""
from __future__ import annotations

import threading
import time
from typing import Any

from fastapi import APIRouter, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response as StarletteResponse

router = APIRouter(tags=["Monitoring"])
_DURATION_BUCKETS: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class _MetricsRegistry:
    """Thread-safe in-memory Prometheus OpenMetrics store strictly free of PII/high-cardinality labels."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._hist_buckets: dict[tuple[str, tuple[tuple[str, str], ...], str], int] = {}
        self._hist_sums: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._hist_counts: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}

    def inc(self, name: str, labels: dict[str, str] | None = None, amount: float = 1.0) -> None:
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + amount

    def set_gauge(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            self._gauges[key] = value

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        lbl = tuple(sorted((labels or {}).items()))
        with self._lock:
            for b in _DURATION_BUCKETS:
                b_str = str(b)
                if value <= b:
                    bk = (name, lbl, b_str)
                    self._hist_buckets[bk] = self._hist_buckets.get(bk, 0) + 1
            inf_k = (name, lbl, "+Inf")
            self._hist_buckets[inf_k] = self._hist_buckets.get(inf_k, 0) + 1
            self._hist_sums[(name, lbl)] = self._hist_sums.get((name, lbl), 0.0) + value
            self._hist_counts[(name, lbl)] = self._hist_counts.get((name, lbl), 0) + 1

    def render_prometheus_text(self) -> str:
        """Formats all registered counters, gauges, and histograms in Prometheus 0.0.4 text format."""
        lines: list[str] = [
            "# HELP chatbot_http_requests_total Total HTTP requests handled by route group and status class.",
            "# TYPE chatbot_http_requests_total counter",
        ]
        with self._lock:
            for (name, lbl), val in sorted(self._counters.items()):
                lstr = ",".join(f'{k}="{v}"' for k, v in lbl)
                lines.append(f"{name}{{{lstr}}} {val}" if lstr else f"{name} {val}")
            for (name, lbl), val in sorted(self._gauges.items()):
                lstr = ",".join(f'{k}="{v}"' for k, v in lbl)
                lines.append(f"{name}{{{lstr}}} {val}" if lstr else f"{name} {val}")
            seen_hists: set[tuple[str, tuple[tuple[str, str], ...]]] = set(self._hist_counts.keys())
            for name, lbl in sorted(seen_hists):
                base_l = ",".join(f'{k}="{v}"' for k, v in lbl)
                for b_str in (*[str(b) for b in _DURATION_BUCKETS], "+Inf"):
                    cnt = self._hist_buckets.get((name, lbl, b_str), 0)
                    full_l = f'{base_l},le="{b_str}"' if base_l else f'le="{b_str}"'
                    lines.append(f"{name}_bucket{{{full_l}}} {cnt}")
                lines.append(f"{name}_sum{{{base_l}}} {self._hist_sums.get((name, lbl), 0.0):.6f}")
                lines.append(f"{name}_count{{{base_l}}} {self._hist_counts.get((name, lbl), 0)}")
        return "\n".join(lines) + "\n"


metrics_registry = _MetricsRegistry()


def _normalize_route_group(path: str) -> str:
    """Collapses dynamic ID path segments into low-cardinality route groups."""
    if path.startswith("/sessions"):
        return "/sessions"
    if path.startswith("/entities"):
        return "/entities"
    if path.startswith("/health"):
        return "/health"
    if path in ("/chat", "/metrics", "/sync"):
        return path
    return "/other"


class PrometheusMetricsMiddleware(BaseHTTPMiddleware):
    """Records HTTP request counters and latency histograms safely with zero PII labels."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> StarletteResponse:
        t0 = time.perf_counter()
        route_grp = _normalize_route_group(request.url.path)
        try:
            response = await call_next(request)
            status_cls = f"{response.status_code // 100}xx"
        except Exception:
            status_cls = "5xx"
            metrics_registry.inc("chatbot_http_requests_total", {"route": route_grp, "method": request.method, "status_class": status_cls})
            raise
        dt = time.perf_counter() - t0
        metrics_registry.inc("chatbot_http_requests_total", {"route": route_grp, "method": request.method, "status_class": status_cls})
        metrics_registry.observe("chatbot_http_request_duration_seconds", dt, {"route": route_grp})
        return response


@router.get("/metrics")
def get_prometheus_metrics() -> Response:
    """Exposes low-cardinality Prometheus v0.0.4 metrics for monitoring dashboards."""
    return Response(
        content=metrics_registry.render_prometheus_text(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
