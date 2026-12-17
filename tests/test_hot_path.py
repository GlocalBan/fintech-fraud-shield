import asyncio
import re

import pytest
import test_scoring_acid_and_locks as scoring
from sqlalchemy import event, text

from backend.app.services import scoring_service
from scripts.benchmark_latency import options

stack = scoring.stack
live = scoring.live


def test_disk_phase_profiling():
    args = options(["--mode", "container-disk-load", "--profile", "--concurrency", "25"])
    assert args.profile and args.concurrency == [25]


@pytest.mark.asyncio
async def test_hot_entities_parallel(live, monkeypatch):
    client, state = live
    entered, release = asyncio.Event(), asyncio.Event()
    predict = scoring_service.predict

    async def pause_leader(session, state, tx, *args):
        if tx.external_tx_id == "parallel-0":
            entered.set()
            await release.wait()
        return await predict(session, state, tx, *args)

    async def send(index):
        body = scoring.body(f"parallel-{index}")
        body["device_id"] = "one-device"
        assert body["features"]["P_emaildomain"] == "gmail.com"
        return await client.post("/v1/scoring", json=body, headers={"Idempotency-Key": body["external_tx_id"]})

    monkeypatch.setattr(scoring_service, "predict", pause_leader)
    async with asyncio.TaskGroup() as group:
        first = group.create_task(send(0))
        await asyncio.wait_for(entered.wait(), timeout=15)
        others = [group.create_task(send(i)) for i in range(1, 25)]
        try:
            done, _ = await asyncio.wait(others, timeout=10)
        finally:
            release.set()
    assert len(done) == 24
    print("Shared gmail.com and one-device, 24/24 completed before leader release")
    assert all(t.result().status_code == 200 for t in [first, *others])
    await state.shadow.queue.join()
    assert (await scoring.counts(state))[:2] == (25, 25)
    async with state.db.session() as session:
        vectors = (await session.scalars(text("SELECT feature_vector FROM fraud_predictions"))).all()
    assert all(v[9:16] == [0] * 7 for v in vectors)
    item = scoring.body("after-parallel")
    item.update(device_id="one-device", tx_timestamp="2026-12-01T11:00:01Z")
    after = await client.post("/v1/scoring", json=item, headers={"Idempotency-Key": "after-parallel"})
    assert after.status_code == 200
    async with state.db.session() as session:
        row = await session.scalar(
            text("SELECT feature_vector FROM fraud_predictions WHERE transaction_id=:id"),
            {"id": after.json()["transaction_id"]},
        )
    assert row[9:16] == [25, 25, 25, 0, 25, 25, 0]


def check_lock_count(executed_statements):
    calls = [len(re.findall(r"\bpg_advisory_xact_lock\s*\(", stmt, re.IGNORECASE)) for stmt in executed_statements]
    assert all(count <= 1 for count in calls), calls
    assert sum(calls) <= 1, calls


def test_lock_count_distinguishes_aliases_and_separate_calls():
    call = "pg_advisory_xact_lock ($1, hashtext($2))"
    check_lock_count([f"SELECT {call} AS pg_advisory_xact_lock_1"])
    with pytest.raises(AssertionError):
        check_lock_count([f"SELECT {call}, {call}"])
    with pytest.raises(AssertionError):
        check_lock_count([f"SELECT {call}", f"SELECT {call.upper()}"])


@pytest.mark.asyncio
async def test_no_coarse_locks_or_speculative_aggregates(live):
    client, state = live
    assert (await scoring.post(client, "prime")).status_code == 200
    await state.shadow.queue.join()
    queries = []

    @event.listens_for(state.db.engine.sync_engine, "before_cursor_execute")
    def capture(conn, cursor, sql, params, context, many):
        if asyncio.current_task() not in (state.shadow.worker, state.projection_batcher.worker):
            queries.append(sql.lower())

    try:
        item = {**scoring.body("ordinary"), "device_id": "ordinary-device"}
        response = await client.post("/v1/scoring", json=item, headers={"Idempotency-Key": "ordinary"})
    finally:
        event.remove(state.db.engine.sync_engine, "before_cursor_execute", capture)
    assert response.status_code == 200
    statement = " ".join(queries)
    check_lock_count(queries)
    assert "count(distinct" not in statement and "sum(transactions.amount)" not in statement
    assert len(queries) == 2 and not any(q.startswith("update") for q in queries)


@pytest.mark.asyncio
async def test_lua_cap_signal(live):
    _, state = live
    kwargs = {
        "external_tx_id": "probe",
        "tx_ts": 1001,
        "card_uid": "x",
        "amount": 1,
        "device_id": "probe-device",
        "read_only": True,
        "check_projection": True,
    }
    assert (await state.store.velocity(**kwargs))["cap_hit"] == 0
    key = "{fraud:config:token}:device:probe-device"
    await state.store.io.run(state.redis.zadd(key, {f"x{i}|card-{i}": 1000000000 for i in range(500)}))
    assert (await state.store.velocity(**kwargs))["cap_hit"] == 1
