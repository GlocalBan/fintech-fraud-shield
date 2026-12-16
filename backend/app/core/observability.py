import json
import logging
from datetime import UTC, datetime
from time import perf_counter

from fastapi import FastAPI, Response
from prometheus_client import CollectorRegistry, Counter, Histogram
from starlette.types import ASGIApp, Message, Receive, Scope, Send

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

    class Observe:
        def __init__(self, app: ASGIApp):
            self.app = app

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            if scope["type"] != "http":
                await self.app(scope, receive, send)
                return
            started = perf_counter()
            status = 500

            async def capture(message: Message) -> None:
                nonlocal status
                if message["type"] == "http.response.start":
                    status = message["status"]
                await send(message)

            try:
                await self.app(scope, receive, capture)
            finally:
                route = getattr(scope.get("route"), "path", "unmatched")
                requests.labels(route, status).inc()
                latency.labels(route).observe(perf_counter() - started)
                logger.info("http_request", extra={"method": scope["method"], "route": route, "status": status})

    app.add_middleware(Observe)

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(app.state.scoring_metrics.render(), headers={"Content-Type": CONTENT_TYPE})
