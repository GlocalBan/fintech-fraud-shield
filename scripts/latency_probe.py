"""Opt-in instrumentation for the isolated benchmark process only."""

import asyncio
import json
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from time import perf_counter_ns

from sqlalchemy import event

_current: ContextVar[dict[str, float] | None] = ContextVar("phase_sample", default=None)


@contextmanager
def phase(name):
    row = _current.get()
    if row is None:
        yield
        return
    start = perf_counter_ns()
    try:
        yield
    finally:
        row[name] = row.get(name, 0) + (perf_counter_ns() - start) / 1e6


def install(state):
    db = state.db
    engine = db.engine.sync_engine
    pool = engine.pool
    lookup = state.store.lookup
    velocity = state.store.velocity
    transaction = db.transaction
    from backend.app.services import scoring_service

    score = scoring_service.score

    async def timed_score(*args, **kwargs):
        with phase("score_wall_ms"):
            return await score(*args, **kwargs)

    scoring_service.score = timed_score

    @asynccontextmanager
    async def timed_tx():
        with phase("db_scope_ms"):
            row = _current.get()
            extra = row is not None and row["write_scopes"] > 0
            if row is not None:
                row["write_scopes"] += 1
            scope_start = perf_counter_ns()
            async with transaction() as session:
                yield session
                mark = perf_counter_ns()
            row = _current.get()
            if row is not None:
                if extra:
                    row["tx2_ms"] += (perf_counter_ns() - scope_start) / 1e6
                row["tx_exit_ms"] = row.get("tx_exit_ms", 0) + (perf_counter_ns() - mark) / 1e6

    db.transaction = timed_tx

    async def timed_velocity(**kw):
        with phase("redis_wall_ms"):
            return await velocity(**kw)

    state.store.velocity = timed_velocity

    async def timed_lookup(**kw):
        with phase("redis_read" if kw.get("read_only") else "redis_write"):
            return await lookup(**kw)

    def wrap(obj, method, name):
        original = getattr(obj, method)

        def timed(*args, **kwargs):
            with phase(name):
                return original(*args, **kwargs)

        setattr(obj, method, timed)

    from sqlalchemy.ext.asyncio import AsyncSession

    close = AsyncSession.close

    async def timed_close(session):
        with phase("session_close_ms"):
            await close(session)

    AsyncSession.close = timed_close  # type: ignore[method-assign]  # process-local profiling hook
    wrap(pool, "_return_conn", "pool_checkin_ms")
    wrap(pool, "connect", "pool_checkout_ms")
    wrap(engine.dialect, "do_commit", "tx_commit_ms")

    @event.listens_for(pool, "checkout")
    def checkout(connection, record, proxy):
        record.info["held_since"] = perf_counter_ns()

    @event.listens_for(pool, "checkin")
    def checkin(connection, record):
        row = _current.get()
        start = record.info.pop("held_since", None)
        if row is not None and start is not None:
            row["db_conn_hold_ms"] += (perf_counter_ns() - start) / 1e6

    # Isolated probe process. Capture dispatch and resumption separately from kernel time.
    to_thread = asyncio.to_thread

    async def dispatched(fn, *args, **kwargs):
        if fn in (state.registry.predict, state.registry.reasons):
            with phase("inference_wall_ms" if fn == state.registry.predict else "shap_ms"):
                return await to_thread(fn, *args, **kwargs)
        return await to_thread(fn, *args, **kwargs)

    asyncio.to_thread = dispatched  # type: ignore[assignment]  # process-local dispatch probe
    state.store.lookup = timed_lookup
    wrap(state.registry, "predict", "onnx_infer")
    wrap(state.registry, "reasons", "shap")
    wrap(state.shadow, "submit", "shadow_enqueue")
    wrap(state.scoring_metrics, "record", "metrics")
    wrap(engine.dialect, "do_ping", "pool_ping")

    @event.listens_for(engine, "before_cursor_execute")
    def count(conn, cursor, sql, params, context, many):
        row = _current.get()
        if row is not None:
            row["sql"] += 1
            context.probe_start = perf_counter_ns()

    @event.listens_for(engine, "after_cursor_execute")
    def finish(conn, cursor, sql, params, context, many):
        row = _current.get()
        if row is not None:
            label = (
                "claim"
                if "INSERT INTO transactions" in sql
                else "history"
                if sql.startswith("SELECT")
                else "project"
                if sql.startswith("UPDATE scoring_outbox")
                else "persist"
            )
            row[label] = row.get(label, 0) + (perf_counter_ns() - context.probe_start) / 1e6


def profiled(app):
    async def handle(scope, receive, send):
        if scope.get("path") != "/v1/scoring":
            return await app(scope, receive, send)
        if not getattr(app.state, "profiled", False):
            install(app.state)
            app.state.profiled = True
        row = dict.fromkeys(("pool_ping", "db_conn_hold_ms", "shap_ms", "event_loop_lag_ms"), 0.0)
        row.update(sql=0, write_scopes=0, tx2_ms=0.0, session_close_ms=0.0, pool_checkin_ms=0.0)
        start = perf_counter_ns()
        loop = asyncio.get_running_loop()

        timer: asyncio.TimerHandle

        def sample(target):
            nonlocal timer
            row["event_loop_lag_ms"] = max(row["event_loop_lag_ms"], (loop.time() - target) * 1000)
            target = loop.time() + 0.005
            timer = loop.call_at(target, sample, target)

        due = loop.time() + 0.005
        timer = loop.call_at(due, sample, due)
        token = _current.set(row)

        async def report(message):
            if message["type"] == "http.response.start":
                row["server_ms"] = (perf_counter_ns() - start) / 1e6
                message["headers"].append((b"x-benchmark", json.dumps(row).encode("ascii")))
            await send(message)

        try:
            await app(scope, receive, report)
        finally:
            timer.cancel()
            _current.reset(token)

    return handle


def create():
    from backend.app.main import create_app

    return profiled(create_app())


if __name__ == "__main__":
    import uvicorn

    from backend.app.main import create_app

    uvicorn.run(profiled(create_app()), host="0.0.0.0", port=8000, access_log=False)
