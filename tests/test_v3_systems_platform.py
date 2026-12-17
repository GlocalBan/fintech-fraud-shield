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

    # Race the shutdown flush with an outstanding lease, after the claim commits.
    claimed, flushed_event = asyncio.Event(), asyncio.Event()

    async def producing(*args, **kwargs):
        claimed.set()
        await flushed_event.wait()

    async def shutdown():
        await asyncio.wait_for(claimed.wait(), timeout=5)
        try:
            return await batch.stop_and_flush()
        finally:
            flushed_event.set()

    try:
        producer = AsyncMock(send_and_wait=producing)
        flushed, sent = await asyncio.gather(shutdown(), relay_batch(state.db, producer))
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
    assert limits == [guard.minimum] * 15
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
        assert await session.scalar(text("SELECT traceparent FROM scoring_outbox")) == trace
    await state.shadow.queue.join()
    await state.projection_batcher.flush()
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


def test_sustained_overload():
    guard = Gradient2()
    for _ in range(40):
        guard.observe(10.0)
    assert guard.limit == 64
    for _ in range(100):
        guard.observe(200.0)
        assert guard.limit == 16
    assert guard.noload == pytest.approx(200 - 190 * 0.998**100)
    previous = guard.noload
    guard.observe(10.0)
    assert guard.noload == pytest.approx(previous * 0.9 + 1)


@pytest.mark.asyncio
async def test_validation_does_not_train_controller(live):
    client, state = live
    guard = state.admission
    for i in range(8):
        assert (await scoring.post(client, f"invalid-{i}", -1)).status_code == 422
    assert guard.samples == guard.inflight == 0
    assert (await scoring.post(client, "valid")).status_code == 200
    assert guard.samples == 1


@pytest.mark.asyncio
async def test_projection_retry_sweep_and_sticky_degraded(live, monkeypatch):
    from sqlalchemy.exc import OperationalError

    from backend.app.services import projection_batcher as projection

    client, state = live
    batch = state.projection_batcher
    await batch.stop_and_flush()
    healthy = await scoring.post(client, "healthy")
    assert healthy.status_code == 200
    original = state.store.velocity

    async def failed_write(**kw):
        if not kw.get("read_only"):
            return None
        return await original(**kw)

    with monkeypatch.context() as patch:
        patch.setattr(state.store, "velocity", failed_write)
        failed = await scoring.post(client, "fail")
        assert failed.headers["X-Fraud-Degraded-Mode"] == "true"
    await state.shadow.queue.join()
    attempts = {"mark": 0, "degraded": 0}
    original_write = batch._write

    async def fail(statement, ids):
        name = "mark" if statement is projection.MARK else "degraded"
        attempts[name] += 1
        if name == "degraded" or attempts[name] == 1:
            raise OperationalError("injected", {}, OSError("offline"))
        return await original_write(statement, ids)

    with monkeypatch.context() as patch:
        patch.setattr(batch, "_write", fail)
        await batch.flush()
    assert attempts == {"mark": 2, "degraded": 3}
    assert state.scoring_metrics.dropped._value.get() == 1
    assert state.scoring_metrics.rows._value.get() == 1
    async with state.db.transaction() as s:
        assert await s.scalar(text("SELECT count(*) FROM scoring_outbox WHERE NOT projected")) == 1
        await s.execute(text("UPDATE scoring_outbox SET created_at=now()-interval '10 seconds' WHERE NOT projected"))
    # A fresh background task has no memory of the failed DEGRADED update.
    batch.start()
    async with asyncio.timeout(6):
        while True:
            async with state.db.session() as s:
                if await s.scalar(text("SELECT bool_and(projected) FROM scoring_outbox")):
                    break
            await asyncio.sleep(0.05)
    assert "fraud_projection_pending_age_seconds" in (await client.get("/metrics")).text
    async with state.db.session() as s:
        assert (
            await s.scalar(
                text("SELECT payload->'_policy'->'degraded_mode' FROM scoring_outbox WHERE transaction_id=:id"),
                {"id": failed.json()["transaction_id"]},
            )
            is True
        )
    replay = await scoring.post(client, "fail")
    assert replay.content == failed.content and replay.headers["X-Fraud-Degraded-Mode"] == "true"
    assert (await scoring.post(client, "healthy")).headers["X-Fraud-Degraded-Mode"] == "false"


@pytest.mark.asyncio
async def test_hot_card_bounded_inline_and_sweep(live, monkeypatch):
    client, state = live
    batch = state.projection_batcher
    await batch.stop_and_flush()
    # Restore a backlog with no Redis receipts, as after an outage.
    for i in range(12):
        assert (await scoring.post(client, f"hot-{i}")).status_code == 200
    await batch.flush()
    await state.shadow.queue.join()
    await state.store.io.run(state.redis.flushdb())
    async with state.db.transaction() as s:
        await s.execute(text("UPDATE transactions SET card_uid='hot'"))
        await s.execute(text("UPDATE scoring_outbox SET projected=false,created_at=now()-interval '12 seconds'"))
    original = state.store.velocity
    repairs = []

    async def track(**kw):
        if not kw.get("read_only") and kw["external_tx_id"] != "fresh":
            repairs.append(kw["external_tx_id"])
        return await original(**kw)

    with monkeypatch.context() as patch:
        patch.setattr(state.store, "velocity", track)
        body = {**scoring.body("fresh"), "card_uid": "hot", "tx_timestamp": "2026-12-01T11:00:01Z"}
        reply = await client.post("/v1/scoring", json=body, headers={"Idempotency-Key": "fresh"})
    assert len(repairs) == len(set(repairs)) == 5
    assert reply.status_code == 200
    await batch.flush()
    async with state.db.session() as s:
        assert await s.scalar(text("SELECT count(*) FROM scoring_outbox WHERE NOT projected")) == 7
        assert await s.scalar(
            text("SELECT feature_vector->>5 FROM fraud_predictions WHERE transaction_id=:id"),
            {"id": reply.json()["transaction_id"]},
        ) in ("12", "12.0")
    await batch.sweep_pending()
    await batch.flush()
    async with state.db.session() as s:
        assert await s.scalar(text("SELECT bool_and(projected) FROM scoring_outbox"))
    assert await state.store.io.run(state.redis.zcard("{fraud:config:token}:card:hot")) == 13


@pytest.mark.asyncio
async def test_release_requires_durable_commits(stack):
    from backend.app.db.session import Database
    from backend.app.main import create_app

    db = Database(stack.database_url.get_secret_value())
    try:
        async with db.transaction() as s:
            await s.execute(text("ALTER DATABASE fraud SET synchronous_commit TO off"))
        app = create_app(stack)
        with pytest.raises(RuntimeError, match="synchronous_commit"):
            async with app.router.lifespan_context(app):
                pytest.fail("Release started with synchronous_commit=off")
    finally:
        async with db.transaction() as s:
            await s.execute(text("ALTER DATABASE fraud RESET synchronous_commit"))
        await db.dispose()


@pytest.mark.asyncio
async def test_mark_lock_defers_relay_until_commit(live):
    from backend.app.services.projection_batcher import MARK

    client, state = live
    await state.projection_batcher.stop_and_flush()
    reply = await scoring.post(client, "locked")
    await state.shadow.queue.join()
    uid = UUID(reply.json()["transaction_id"])
    producer = AsyncMock()
    async with state.db.transaction() as writer:
        assert (await writer.execute(MARK, {"ids": [uid]})).rowcount == 1
        assert await relay_batch(state.db, producer) == 0
        producer.send_and_wait.assert_not_awaited()
        assert (
            await writer.execute(text("SELECT projected,published,lease_token,lease_until FROM scoring_outbox"))
        ).one() == (True, False, None, None)
    assert await relay_batch(state.db, producer) == 1
    producer.send_and_wait.assert_awaited_once()
    assert await relay_batch(state.db, producer) == 0


def test_disk_admission_accounting():
    from scripts.benchmark_latency import admission_stats, disk_ok

    stats = admission_stats([True, False, False, False], [200, 503, 503, 500], 0.5)
    assert stats == {"accepted": 1, "admission_503": 2, "other_errors": 1, "success_rps": 2.0}
    assert not disk_ok([False, True], [False, False], 10)
    assert admission_stats([True, True], [200, 200], 1.0)["success_rps"] == 2.0


def test_release_legacy_shape():
    from scripts.verify_platform import check_legacy_filters

    row = {"decision": "BLOCK", "_policy": {}, "_shadow": {}}
    assert check_legacy_filters(row, {"decision": "BLOCK"}) == {"decision": "BLOCK"}
    for k in ("_chronon_snapshot", "_traceparent", "unexpected"):
        with pytest.raises(ValueError, match="legacy"):
            check_legacy_filters({**row, k: None}, {"decision": "BLOCK"})
