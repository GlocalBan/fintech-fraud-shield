import json
import logging
from datetime import UTC, datetime
from time import perf_counter

from fastapi import FastAPI, Request, Response
from prometheus_client import CollectorRegistry, Counter, Histogram
from starlette.middleware.base import RequestResponseEndpoint

from backend.app.core.metrics import CONTENT_TYPE, ScoringMetrics


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        document = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        for field in ("method", "route", "status"):
            if hasattr(record, field):
                document[field] = getattr(record, field)
        return json.dumps(document, separators=(",", ":"))


def install_observability(app: FastAPI) -> None:
    logger = logging.getLogger("fraud.http")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

    registry = CollectorRegistry()
    app.state.scoring_metrics = ScoringMetrics(registry)
    app.state.shadow_errors = Counter("fraud_shadow_errors", "Failed or dropped shadow scores", registry=registry)
    requests = Counter("fraud_http_requests", "HTTP requests", ("route", "status"), registry=registry)
    latency = Histogram("fraud_http_duration_seconds", "HTTP response time", ("route",), registry=registry)

    @app.middleware("http")
    async def observe(request: Request, call_next: RequestResponseEndpoint) -> Response:
        status = 500
        started = perf_counter()
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", "unmatched")
            requests.labels(route, status).inc()
            latency.labels(route).observe(perf_counter() - started)
            logger.info("http_request", extra={"method": request.method, "route": route, "status": status})

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(app.state.scoring_metrics.render(), headers={"Content-Type": CONTENT_TYPE})
