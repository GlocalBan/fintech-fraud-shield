"""Worker-local, event-loop confined admission for the scoring endpoint."""

import math
from time import perf_counter

from backend.app.core.errors import problem


class Gradient2:
    def __init__(self, minimum=16, initial=32, maximum=64):
        if not 1 <= minimum <= initial <= maximum:
            raise ValueError("Invalid admission limits")
        self.minimum = minimum
        self.limit = float(initial)
        self.maximum = maximum
        self.inflight = 0
        self.samples = 0
        self.noload = 0.0
        self.actual = 0.0

    def observe(self, ms):
        self.samples += 1
        if self.samples <= 5:
            return
        ms = max(2.0, ms)
        self.actual = 0.2 * ms + 0.8 * self.actual if self.actual else ms
        # Both EWMAs sample the same RTT. Cascading them doubles the lag on a step in load.
        if not self.noload:
            self.noload = ms
        elif ms < self.noload:
            self.noload = 0.1 * ms + 0.9 * self.noload
        else:
            self.noload = 0.002 * ms + 0.998 * self.noload
        gradient = self.noload / self.actual
        # Never offset contraction with additive growth.
        next_limit = self.limit * gradient
        if gradient >= 1.0:
            next_limit += math.sqrt(self.limit)
        self.limit = max(self.minimum, min(self.maximum, next_limit))


class Admission:
    def __init__(self, app, state):
        self.app = app
        self.state = state

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/v1/scoring" or self.state.error:
            return await self.app(scope, receive, send)
        guard = self.state.admission
        cfg = self.state.settings
        pool = self.state.db.engine.pool
        if guard.inflight >= int(guard.limit) or pool.checkedout() >= 0.85 * (cfg.db_pool_size + cfg.db_max_overflow):
            self.state.scoring_metrics.rejected.inc()
            response = problem(503)
            response.headers["Retry-After"] = "1"
            return await response(scope, receive, send)
        guard.inflight += 1
        start = perf_counter()
        success = False

        async def capture(message):
            nonlocal success
            if message["type"] == "http.response.start":
                success = message["status"] == 200
            await send(message)

        try:
            await self.app(scope, receive, capture)
        finally:
            guard.inflight -= 1
        if success:
            guard.observe((perf_counter() - start) * 1000)
