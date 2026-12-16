"""Opt-in instrumentation for the isolated benchmark process only."""

import json
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from time import perf_counter_ns

from sqlalchemy import event

_current = ContextVar("phase_sample", default=None)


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
    transaction = db.transaction
    lookup = state.store.lookup

    @asynccontextmanager
    async def timed_tx():
        row = _current.get()
        name = "db_tx2_projected" if row is not None and "db_tx1_total" in row else "db_tx1_total"
        with phase(name):
            async with transaction() as session:
                yield session
                commit = perf_counter_ns()
            if row is not None:
                row[name + "_commit"] = (perf_counter_ns() - commit) / 1e6

    async def timed_lookup(**kw):
        with phase("redis_read" if kw.get("read_only") else "redis_write"):
            return await lookup(**kw)

    def wrap(obj, method, name):
        original = getattr(obj, method)

        def timed(*args, **kwargs):
            with phase(name):
                return original(*args, **kwargs)

        setattr(obj, method, timed)

    db.transaction = timed_tx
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
                if sql.startswith("INSERT INTO transactions")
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
        row = {"sql": 0, "pool_ping": 0.0}
        token = _current.set(row)

        async def report(message):
            if message["type"] == "http.response.start":
                message["headers"].append((b"x-benchmark", json.dumps(row).encode("ascii")))
            await send(message)

        try:
            await app(scope, receive, report)
        finally:
            _current.reset(token)

    return handle


def create():
    from backend.app.main import create_app

    return profiled(create_app())


if __name__ == "__main__":
    import uvicorn

    from backend.app.main import create_app

    uvicorn.run(profiled(create_app()), host="0.0.0.0", port=8000, access_log=False)
