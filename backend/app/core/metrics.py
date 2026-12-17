"""Worker-local writes and a shared scrape for the Uvicorn release."""

import os

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest, multiprocess

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
STATES = {"CLOSED": 0, "OPEN": 1, "HALF_OPEN": 2}


class ScoringMetrics:
    def __init__(self, registry: CollectorRegistry):
        self.registry = registry
        self.flushes = Counter(
            "fraud_projection_batcher_flushes_total", "Committed projection batches", registry=registry
        )
        self.rows = Counter("fraud_projection_batcher_rows_total", "Rows marked projected", registry=registry)
        self.dropped = Counter("fraud_projection_batcher_dropped_total", "Deferred markers", registry=registry)
        self.depth = Gauge(
            "fraud_projection_batcher_queue_depth", "Queued markers", multiprocess_mode="livesum", registry=registry
        )
        self.rejected = Counter("fraud_admission_rejected_total", "Requests shed before scoring", registry=registry)
        self.multi = bool(os.environ.get("PROMETHEUS_MULTIPROC_DIR"))
        self.requests = Counter(
            "fraud_scoring_requests_total",
            "Successful score responses, including retries",
            ("decision", "degraded"),
            registry=registry,
        )
        self._decisions: dict[tuple[str, str], Counter] = {}
        self._last_breaker = None
        self.duration = Histogram(
            "fraud_scoring_duration_seconds",
            "Wall time of successful scores",
            buckets=(0.001, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5),
            registry=registry,
        )
        self.breaker = Gauge(
            "fraud_redis_circuit_breaker_state",
            "Worst live breaker state: closed 0, open 1, half-open 2",
            multiprocess_mode="livemax",
            registry=registry,
        )
        self.price = Gauge(
            "fraud_queue_lambda",
            "Most recent decision queue price in USD",
            multiprocess_mode="livemostrecent",
            registry=registry,
        )
        self.width = Histogram(
            "fraud_venn_abers_interval_width",
            "IVAP interval width",
            buckets=(0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
            registry=registry,
        )

    def record(self, result, degraded, audit, elapsed, state):
        key = result["decision"], "true" if degraded else "false"
        if key not in self._decisions:
            self._decisions[key] = self.requests.labels(*key)
        self._decisions[key].inc()
        self.duration.observe(elapsed)
        if state != self._last_breaker:
            self.breaker.set(STATES[state])
            self._last_breaker = state
        self.price.set(audit.get("queue_lambda", 0.0))
        if "venn_abers_width" in audit:
            self.width.observe(audit["venn_abers_width"])

    def render(self):
        if not self.multi:
            return generate_latest(self.registry)
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return generate_latest(registry)

    def close(self):
        if self.multi:
            multiprocess.mark_process_dead(os.getpid())
