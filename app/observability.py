"""JSON request logs (no applicant data) and Prometheus-format metrics."""
import json
import logging
import threading
import time
import uuid
from collections import Counter

log = logging.getLogger("copilot")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5)
_lock = threading.Lock()
requests, durations, events = Counter(), Counter(), Counter()
totals = {"sum": 0.0, "count": 0}


def count(event: str) -> None:
    with _lock:
        events[event] += 1


def record(method: str, route: str, status: int, seconds: float) -> None:
    with _lock:
        requests[(method, route, status)] += 1
        totals["sum"] += seconds
        totals["count"] += 1
        for b in BUCKETS:
            if seconds <= b:
                durations[b] += 1


def render() -> str:
    with _lock:
        out = ["# TYPE http_requests_total counter"]
        out += [f'http_requests_total{{method="{m}",route="{r}",status="{s}"}} {n}'
                for (m, r, s), n in sorted(requests.items())]
        out.append("# TYPE http_request_duration_seconds histogram")
        out += [f'http_request_duration_seconds_bucket{{le="{b}"}} {durations[b]}' for b in BUCKETS]
        out += [f'http_request_duration_seconds_bucket{{le="+Inf"}} {totals["count"]}',
                f"http_request_duration_seconds_sum {totals['sum']:.6f}",
                f"http_request_duration_seconds_count {totals['count']}",
                "# TYPE copilot_events_total counter"]
        out += [f'copilot_events_total{{event="{e}"}} {n}' for e, n in sorted(events.items())]
    return "\n".join(out) + "\n"


async def middleware(request, call_next):
    request_id = uuid.uuid4().hex[:12]
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
    finally:
        seconds = time.perf_counter() - start
        route = getattr(request.scope.get("route"), "path", "unmatched")  # template, no ids
        method = request.method if request.method in ("GET", "POST", "HEAD") else "OTHER"
        record(method, route, status, seconds)
        log.info(json.dumps({"request_id": request_id, "method": method, "route": route,
                             "status": status, "ms": round(seconds * 1000, 1)}))
    response.headers.update({
        "X-Request-ID": request_id, "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"})
    return response
