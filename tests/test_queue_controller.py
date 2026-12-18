"""Queue pressure, durable counterfactual inputs and the number of warm-path commands."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
import test_scoring_acid_and_locks as scoring
from alembic import command
from alembic.config import Config
from sqlalchemy import event, text

from backend.app.core.config import Settings
from backend.app.db.session import Database
from backend.app.workers.outbox_relay import relay_batch
from backend.app.workers.stream_consumer import persist
from shared.decision_policy import evaluate_decision

stack = scoring.stack
live = scoring.live


def test_queue_bounds(monkeypatch):
    from shared.decision_policy import effective_breakpoints

    cfg = Settings()
    assert cfg.queue_controller_enabled and cfg.queue_target_review_rate == 0.2
    monkeypatch.setenv("FRAUD_QUEUE_CONTROLLER_ENABLED", "false")
    assert not Settings().queue_controller_enabled
    last = effective_breakpoints(100)
    for penalty in (0.1, 1, 4, 10, 15, 19, 35):
        bounds = effective_breakpoints(100, lambda_queue_penalty=penalty)
        assert bounds[0] > last[0] and bounds[1] < last[1] and bounds[2] == last[2]
        last = bounds
        for i in range(101):
            p = i / 100
            d = evaluate_decision(p, 100, lambda_queue_penalty=penalty)
            assert d.effective_breakpoints == bounds
            assert d.expected_losses["review"] == pytest.approx(4 + penalty + 1 - p + 20 * p)
            assert d.expected_losses[d.action.lower()] == pytest.approx(min(d.expected_losses.values()))
    for p, action in ((0.07, "APPROVE"), (0.44, "BLOCK")):
        assert evaluate_decision(p, 100).action == "REVIEW"
        assert evaluate_decision(p, 100, lambda_queue_penalty=1).action == action
    for value in (-1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            evaluate_decision(0.1, 100, lambda_queue_penalty=value)
        with pytest.raises(ValueError):
            effective_breakpoints(100, lambda_queue_penalty=value)


def test_queue_roundtrip(stack):
    cfg = Config(str(scoring.ROOT / "backend/alembic.ini"))
    cfg.attributes["database_url"] = stack.database_url.get_secret_value()

    async def check(present):
        db = Database(cfg.attributes["database_url"])
        try:
            async with db.session() as session:
                revision = await session.scalar(text("SELECT version_num FROM alembic_version"))
                assert revision == ("0010_outbox_pending_age" if present else "0005_outbox_lease_and_sink_index")
                rows = (
                    await session.execute(
                        text("""SELECT column_name, is_nullable,column_default::float
                    FROM information_schema.columns WHERE table_schema='public'
                    AND table_name IN ('fraud_predictions','scoring_outbox')
                    AND column_name IN ('queue_lambda','effective_review_ops_cost')""")
                    )
                ).all()
                expected = [("queue_lambda", "NO", 0.0), ("effective_review_ops_cost", "NO", 4.0)]
                assert sorted(rows) == sorted(expected * 2 if present else [])
        finally:
            await db.dispose()

    asyncio.run(check(True))
    try:
        command.downgrade(cfg, "0005")
        asyncio.run(check(False))
    finally:
        command.upgrade(cfg, "head")
    asyncio.run(check(True))
    command.check(cfg)
    print("0010 -> 0005 -> head defaults 0/4, Alembic check passed")


@pytest.mark.asyncio
async def test_throttle_and_replay(live, monkeypatch):
    client, state = live
    # Keep the warm-path command budget independent of Docker round-trip latency.
    monkeypatch.setattr("backend.app.services.config_cache.TTL", 180.0)
    monkeypatch.setattr(state.registry, "predict", lambda role, row: 0.065)
    calls = []
    original = state.redis.execute_command

    async def track(name, *args, **kwargs):
        calls.append(name)
        return await original(name, *args, **kwargs)

    monkeypatch.setattr(state.redis, "execute_command", track)
    sql = []

    def count(conn, cursor, statement, *args):
        if asyncio.current_task() not in (state.shadow.worker, state.projection_batcher.worker):
            sql.append(statement)

    engine = state.db.engine.sync_engine
    event.listen(engine, "before_cursor_execute", count)
    decisions = []
    try:
        for i in range(160):
            sql.clear()
            calls.clear()
            response = await scoring.post(client, f"pressure-{i}", 100)
            assert response.status_code == 200 and response.headers["X-Fraud-Degraded-Mode"] == "false"
            decisions.append(response.json()["decision"])
            assert calls == (["EVALSHA", "EVALSHA"] if i else ["EVALSHA", "EVALSHA", "EVALSHA"])
            if i:
                assert len(sql) == 2
    finally:
        event.remove(engine, "before_cursor_execute", count)
    await state.shadow.queue.join()
    rate = decisions[-100:].count("REVIEW") / 100
    assert decisions[0] == "REVIEW" and 0.16 <= rate <= 0.24
    assert evaluate_decision(0.065, 100).action == "REVIEW"
    async with state.db.session() as session:
        rows = (
            await session.execute(
                text("""SELECT f.calibrated_prob,t.amount,f.decision,
             f.queue_lambda,f.effective_review_ops_cost,o.queue_lambda,o.effective_review_ops_cost,o.payload
             FROM fraud_predictions f JOIN transactions t ON t.id=f.transaction_id
             JOIN scoring_outbox o ON o.transaction_id=t.id""")
            )
        ).all()
    assert len(rows) == 160 and max(r[3] for r in rows) > 0
    for prob, amount, action, penalty, cost, out_penalty, out_cost, payload in rows:
        assert penalty == out_penalty == payload["_policy"]["queue_lambda"] == payload["_shadow"]["queue_lambda"]
        assert cost == out_cost == 4 + penalty == payload["_policy"]["effective_review_ops_cost"]
        assert action == evaluate_decision(prob, float(amount), lambda_queue_penalty=penalty).action
    await state.projection_batcher.flush()
    producer = AsyncMock()
    assert await relay_batch(state.db, producer, 200) == 160
    messages = [json.loads(c.kwargs["value"]) for c in producer.send_and_wait.call_args_list]
    msg = next(m for m in messages if m["metadata"]["queue_lambda"] > 0)
    assert msg["metadata"]["effective_review_ops_cost"] == 4 + msg["metadata"]["queue_lambda"]
    assert "_policy" not in msg
    await persist(state.db, msg)
    print(f"review 100% -> {rate:.0%}, SQL=2 EVALSHA=2, replay={len(rows)}/{len(rows)}")


@pytest.mark.asyncio
async def test_queue_dedup_and_open(live, monkeypatch):
    client, state = live
    monkeypatch.setattr(state.registry, "predict", lambda role, row: 0.07)
    await scoring.set_rule(client, "FORCE_REVIEW", "REVIEW", 10)
    for i in range(12):
        assert (await scoring.post(client, f"fixed-{i}", 100)).status_code == 200

    async def snapshot():
        return await state.store.io.run(state.redis.hgetall("{fraud:config:token}:review_queue"))

    await state.projection_batcher.flush()
    before = await snapshot()
    assert float(before[b"lambda"]) > 0
    # Simulate SQL marker loss after EVALSHA committed. The receipt fences dual updates too.
    async with state.db.transaction() as session:
        await session.execute(text("UPDATE scoring_outbox SET projected=false"))
    response = await scoring.post(client, "fixed-11", 100)
    assert response.status_code == 200 and "metadata" not in response.json()
    assert await snapshot() == before
    state.store.breaker._open()
    response = await scoring.post(client, "blind-pressure", 250)
    assert response.status_code == 200 and response.headers["X-Fraud-Degraded-Mode"] == "true"
    async with state.db.session() as session:
        assert (
            await session.execute(
                text("""SELECT queue_lambda,effective_review_ops_cost
          FROM fraud_predictions WHERE transaction_id=:id"""),
                {"id": response.json()["transaction_id"]},
            )
        ).one() == (0.0, 4.0)
    assert await snapshot() == before
    print("dedup unchanged, OPEN lambda=0, effective=4")
