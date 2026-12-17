"""PR-16 live PostgreSQL / Redis tests. Each instance owns its Compose stack."""

import asyncio
from time import perf_counter
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
import test_scoring_acid_and_locks as scoring
from sqlalchemy import event, text

from backend.app.core.admission_control import Gradient2
from backend.app.feature_store.redis_online_store import CONFIG_KEY
from backend.app.services.projection_batcher import AsyncProjectionBatcher
from backend.app.workers.outbox_relay import DrainLimit, relay_batch

stack = scoring.stack
live = scoring.live


@pytest.mark.asyncio
async def test_batch_shutdown_and_lease(live):
    client, state = live
    batch = state.projection_batcher
    await batch.stop_and_flush()
    replies = await asyncio.gather(*(scoring.post(client, f"batch-{i}") for i in range(10)))
    assert all(r.status_code == 200 for r in replies)
    await state.shadow.queue.join()
    ids = [UUID(r.json()["transaction_id"]) for r in replies]
    assert batch.queue.qsize() == 10
    batch.enqueue_nowait(ids[0])
    captured = []

    @event.listens_for(state.db.engine.sync_engine, "before_cursor_execute")
    def capture(conn, cursor, sql, params, *args):
        if "unnest(" in sql.lower():
            captured.append(params[0])

    try:
        flushed, sent = await asyncio.gather(batch.stop_and_flush(), relay_batch(state.db, AsyncMock()))
        assert flushed is None and sent == 10
    finally:
        event.remove(state.db.engine.sync_engine, "before_cursor_execute", capture)
    assert captured == [sorted(ids)]
    async with state.db.session() as session:
        assert await session.scalar(text("SELECT count(*) FROM scoring_outbox WHERE projected AND published")) == 10
        assert (
            await session.scalar(text("SELECT deadlocks FROM pg_stat_database WHERE datname=current_database()")) == 0
        )
    assert batch.queue.empty()
    assert state.scoring_metrics.flushes._value.get() == 1
    assert state.scoring_metrics.rows._value.get() == 10


@pytest.mark.asyncio
async def test_overflow_and_crash_repair(live):
    client, state = live
    batch = state.projection_batcher
    assert isinstance(batch, AsyncProjectionBatcher)
    await batch.stop_and_flush()
    uid = uuid4()
    for _ in range(4096):
        batch.enqueue_nowait(uid)
    assert batch.queue.full()
    async with asyncio.timeout(5):
        first = await scoring.post(client, "overflow")
    assert first.status_code == 200 and state.scoring_metrics.dropped._value.get() == 1
    await batch.flush()
    async with state.db.session() as s:
        assert not await s.scalar(text("SELECT projected FROM scoring_outbox"))

    async def snapshot():
        return await state.store.io.run(state.redis.hgetall("{fraud:config:token}:review_queue"))

    before = await snapshot()
    batch.start()
    assert first.content == (await scoring.post(client, "overflow")).content
    await batch.flush()
    assert await snapshot() == before and before
    async with state.db.session() as s:
        assert await s.scalar(text("SELECT count(*) FROM scoring_outbox WHERE projected")) == 1
    assert await state.store.io.run(state.redis.zcard("{fraud:config:token}:card:card_overflow")) == 1


@pytest.mark.asyncio
async def test_epoch_cas(live):
    client, state = live
    store = state.store
    assert await store.publish("new", 9007199254740993)
    assert not await store.publish("old", 9007199254740992)
    assert not await store.publish("conflict", 9007199254740993)
    assert 0 < await store.io.run(state.redis.ttl(CONFIG_KEY)) <= 30
    data = await store.velocity(
        external_tx_id="probe", tx_ts=42, amount=1, card_uid="card", read_only=True, check_projection=True
    )
    assert data["_config_token"] == "new" and data["_config_epoch"] == 9007199254740993
    await store.io.run(state.redis.flushdb())
    assert (await scoring.post(client, "epoch")).status_code == 200
    epoch = state.config.current.epoch
    await scoring.set_rule(client, "FORCE_REVIEW", "REVIEW", 1)
    assert state.config.current.epoch > epoch
    assert 0 < await store.io.run(state.redis.ttl(CONFIG_KEY)) <= 30


@pytest.mark.asyncio
async def test_failed_publication_recovered(live, monkeypatch):
    client, state = live
    assert (await scoring.post(client, "cold")).json()["decision"] == "APPROVE"
    old = state.config.current
    with monkeypatch.context() as patch:
        patch.setattr(state.store, "publish", AsyncMock(return_value=False))
        await scoring.set_rule(client, "FORCE_REVIEW", "REVIEW", 1)
    state.config.current = old
    assert (await scoring.post(client, "next")).json()["decision"] == "REVIEW"
    assert state.config.current.epoch > old.epoch
    assert (await state.store.io.run(state.redis.get(CONFIG_KEY))).decode("utf-8").endswith(state.config.current.token)


def test_gradient():
    guard = Gradient2()
    for _ in range(5):
        guard.observe(8.0)
    assert guard.limit == 32
    guard.observe(8.0)
    assert 32 < guard.limit <= 64
    for _ in range(50):
        guard.observe(30.0)
    limits = []
    for _ in range(15):
        guard.observe(130.0)
        limits.append(guard.limit)
    assert 17 < min(limits) < 64
    for _ in range(30):
        guard.observe(100.0)
    assert 16 <= guard.limit <= 64


@pytest.mark.asyncio
async def test_fast_rejection(live, monkeypatch):
    client, state = live
    assert (await scoring.post(client, "ordinary")).status_code == 200
    guard = state.admission
    for mode in ("limit", "pool"):
        with monkeypatch.context() as patch:
            if mode == "limit":
                patch.setattr(guard, "inflight", 64)
            else:
                patch.setattr(state.db.engine.pool, "checkedout", lambda: 21)
            start = perf_counter()
            reply = await scoring.post(client, mode)
            elapsed = 1000 * (perf_counter() - start)
            assert (reply.status_code, reply.headers["Retry-After"]) == (503, "1") and elapsed < 5
            assert (await client.get("/metrics")).status_code == 200
    assert state.scoring_metrics.rejected._value.get() == 2


@pytest.mark.asyncio
async def test_pacing(monkeypatch):
    clock = [10.0]

    async def sleep(delay):
        clock[0] += delay

    throttle = DrainLimit(25, clock=lambda: clock[0], sleep=sleep)
    for _ in range(51):
        await throttle.acquire()
    assert clock[0] == pytest.approx(12.0)
    with pytest.raises(ValueError):
        DrainLimit(0)


TRACE = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"


def test_trace_context():
    from backend.app.core.trace_context import child, valid

    assert valid(TRACE)
    assert child(TRACE)[:36] == TRACE[:36] and child(TRACE) != TRACE
    for bad in (
        None,
        TRACE.upper(),
        TRACE + "\n",
        TRACE + "\r\nbad",
        TRACE[3:],
        TRACE.replace("00-", "ff-", 1),
        TRACE.replace(TRACE[3:35], "0" * 32),
        TRACE.replace(TRACE[36:52], "0" * 16),
    ):
        assert not valid(bad)
        assert valid(child(bad)) and child(bad)[3:35] != TRACE[3:35]


@pytest.mark.asyncio
async def test_trace_flow(live, capsys):
    import json
    from types import SimpleNamespace

    from backend.app.workers.stream_consumer import consume_one

    client, state = live
    headers = {"traceparent": TRACE, "Idempotency-Key": "trace"}
    first = await client.post("/v1/scoring", json=scoring.body("trace"), headers=headers)
    assert first.status_code == 200
    trace = first.headers["traceparent"]
    assert trace[:36] == TRACE[:36] and trace != TRACE
    assert (await scoring.post(client, "trace", key="trace")).content == first.content
    async with state.db.session() as session:
        assert await session.scalar(text("SELECT payload->>'_traceparent' FROM scoring_outbox")) == trace
    producer = AsyncMock()
    assert await relay_batch(state.db, producer) == 1
    args = producer.send_and_wait.await_args.kwargs
    assert args["headers"] == [("traceparent", trace.encode("ascii"))]
    consumer = AsyncMock()
    consumer.getone.return_value = SimpleNamespace(topic="test", partition=0, offset=4, **args)
    await consume_one(state.db, consumer)
    log = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert log["traceparent"] == trace and log["trace_id"] == TRACE[3:35]


@pytest.mark.asyncio
async def test_secure_defaults(monkeypatch):
    import httpx

    from backend.app.core.config import Settings
    from backend.app.main import create_app

    for name in ("FRAUD_ADMIN_TOKEN", "FRAUD_REQUIRE_ADMIN_TOKEN", "ADMIN_TOKEN", "REQUIRE_ADMIN_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    assert Settings().require_admin_token
    for invalid in (None, "", "short", "prefix_placeholder_suffix", "CHANGE-ME-before-deploy"):
        with pytest.raises(RuntimeError, match="FRAUD_ADMIN_TOKEN"):
            Settings(admin_token=invalid).validate_release()
    rule = {
        "rule_id": "abc",
        "priority": 1,
        "action": "BLOCK",
        "enabled": True,
        "all": [{"field": "amount", "op": "gte", "value": 1}],
    }
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://test") as client:
        for method, path, body in (
            ("GET", "rules", None),
            ("PUT", "rules/abc", rule),
            ("POST", "models/a/promote", None),
            ("POST", "models/a/rollback", None),
        ):
            for headers, status in (({}, 401), ({"X-Admin-Token": "wrong"}, 403)):
                assert (await client.request(method, "/v1/" + path, headers=headers, json=body)).status_code == status


def test_isolated_worker_imports():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, backend.app.workers.outbox_relay, backend.app.workers.stream_consumer\n"
                "assert not set(sys.modules).intersection({'fastapi','uvicorn','onnxruntime','numpy','joblib','sklearn'})"
            ),
        ],
        encoding="utf-8",
        timeout=30,
        check=True,
    )


def test_benchmark_batch_accounting():
    from scripts.benchmark_latency import batch_ratio

    assert batch_ratio((20, 3, 0), (170, 13, 0), 150) == 15.0
    for incomplete in ((169, 13, 0), (170, 3, 0), (170, 13, 1), (170, 2, 0)):
        with pytest.raises(ValueError):
            batch_ratio((20, 3, 0), incomplete, 150)
