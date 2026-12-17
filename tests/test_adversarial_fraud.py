"""Behavior and outage tests using the same disposable scoring stack as the ACID suite."""

import asyncio
from time import perf_counter

import pandas as pd
import pytest
import test_scoring_acid_and_locks as scoring
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import text
from test_scoring_acid_and_locks import body, check, post, set_rule

from ml.src.offline_feature_store import compute_features

stack = scoring.stack
live = scoring.live


async def send(client, key, amount, index=0, missing=False):
    item = body(key, amount)
    item.update(card_uid="card-burst", tx_timestamp=f"2026-12-01T11:00:{index:02d}Z")
    if missing:
        item["features"].pop("P_emaildomain")
        item["features"].pop("addr1")
    response = await client.post("/v1/scoring", json=item, headers={"Idempotency-Key": key})
    return check(response, "post", "/v1/scoring", 200)


async def audit(state, key):
    await state.projection_batcher.flush()
    async with state.db.session() as session:
        return (
            await session.execute(
                text("""SELECT payload->'_policy', projected FROM scoring_outbox o
            JOIN transactions t ON t.id=o.transaction_id WHERE external_tx_id=:key"""),
                {"key": key},
            )
        ).one()


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["timeout", "disconnect"])
async def test_outage_recovery(live, monkeypatch, fault):
    client, state = live
    original = state.store.lookup
    calls = []

    async def offline(**kwargs):
        calls.append(kwargs)
        if fault == "timeout":
            await asyncio.sleep(1)
        raise RedisConnectionError("offline")

    monkeypatch.setattr(state.store, "lookup", offline)
    monkeypatch.setattr(state.registry, "predict", lambda role, row: 0.001)
    for i in range(6):
        response = await post(client, f"blind-{i}", 250)
        assert check(response, "post", "/v1/scoring", 200)["decision"] == "REVIEW"
        assert response.headers["X-Fraud-Degraded-Mode"] == "true"
        meta, projected = await audit(state, f"blind-{i}")
        assert not projected and meta["degraded_mode"] and meta["guard"] == "DEGRADED_HIGH_AMOUNT"
    breaker = state.store.breaker
    assert len(calls) == 5 and breaker.state == "OPEN"
    start = perf_counter()
    assert await state.store.velocity() is None
    elapsed = (perf_counter() - start) * 1000
    assert elapsed < 1 and len(calls) == 5
    assert (await post(client, "blind-0", 250)).headers["X-Fraud-Degraded-Mode"] == "true"
    breaker.retry_at = 0

    async def healthy(**kwargs):
        if kwargs.get("read_only"):
            assert breaker.state == "HALF_OPEN"
        return await original(**kwargs)

    monkeypatch.setattr(state.store, "lookup", healthy)
    response = await post(client, "back", 250)
    assert response.headers["X-Fraud-Degraded-Mode"] == "false" and breaker.state == "CLOSED"
    assert (await audit(state, "back"))[1]
    monkeypatch.setattr(state.store, "lookup", original)
    assert (await post(client, "blind-0", 250)).headers["X-Fraud-Degraded-Mode"] == "true"
    assert (await audit(state, "blind-0"))[1]
    print(fault, "6x200, OPEN bypass ms", elapsed, "HALF_OPEN -> CLOSED")


@pytest.mark.asyncio
async def test_smurfing(live, monkeypatch):
    client, state = live
    monkeypatch.setattr(state.registry, "predict", lambda role, row: 0.01)
    actions = [(await send(client, f"micro-{i}", 5 + i % 2, i))["decision"] for i in range(7)]
    assert actions[0] == "APPROVE" and actions[-2:] == ["REVIEW", "REVIEW"]
    assert (await audit(state, "micro-5"))[0]["guard"] == "SMALL_CARD_BURST"


@pytest.mark.asyncio
async def test_velocity(live, monkeypatch):
    from backend.app.services.rule_engine import guard_reason

    client, state = live
    monkeypatch.setattr(state.registry, "predict", lambda role, row: 0.001)
    rows = []
    for i in range(11):
        key = f"fast-{i}"
        result = await send(client, key, 30, i)
        rows.append(
            {"external_tx_id": key, "tx_ts": 1000 + i, "amount": 30, "card_uid": "card-burst", "device_id": None}
        )
    offline = compute_features(pd.DataFrame(rows)).set_index("external_tx_id").loc["fast-10"].to_dict()
    assert result["decision"] == "REVIEW"
    assert (await audit(state, "fast-10"))[0]["guard"] == guard_reason(30, offline, False) == "CARD_VELOCITY"


@pytest.mark.asyncio
async def test_missingness(live):
    client, state = live
    await set_rule(client, "HARD_BLOCK", "BLOCK", 200)
    result = await send(client, "missing", 250, missing=True)
    assert result["calibrated_prob"] > 0 and result["decision"] == "BLOCK"
    assert (await audit(state, "missing"))[0]["rule_id"] == "HARD_BLOCK"


@pytest.mark.asyncio
async def test_cold_start(live, monkeypatch):
    client, state = live
    monkeypatch.setattr(state.registry, "predict", lambda role, row: 0.00001)
    assert (await send(client, "cold", 1500))["decision"] == "REVIEW"
    assert (await audit(state, "cold"))[0]["guard"] == "HIGH_DOLLAR_COLD_START"
