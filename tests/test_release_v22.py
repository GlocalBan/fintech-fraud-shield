"""WAVE_12 serving invariants, including live cross-process dependencies."""

import asyncio

import httpx
import numpy as np
import pytest
import test_scoring_acid_and_locks as scoring
from sqlalchemy import text

from backend.app.main import create_app
from shared.feature_spec import SCHEMA_HASH, load_feature_spec

stack = scoring.stack
live = scoring.live


def test_project_contract():
    from backend.app.ml.serving import LEGACY_HASH, FeatureProjectionAdapter

    names = load_feature_spec().contract["x-model-feature-order"]
    matrix = np.arange(16000, dtype=np.float32).reshape(-1, 16)
    adapter = FeatureProjectionAdapter(LEGACY_HASH, names[:12])
    assert abs(adapter.project(matrix) - matrix[:, :12]).max() == 0
    assert FeatureProjectionAdapter(SCHEMA_HASH, names).project(matrix) is matrix
    for bad, order in (
        ("0" * 64, names),
        (LEGACY_HASH, names),
        (SCHEMA_HASH, names[:-1]),
        (LEGACY_HASH, names[:12][::-1]),
    ):
        with pytest.raises(ValueError):
            FeatureProjectionAdapter(bad, order)
    with pytest.raises(ValueError):
        adapter.project(matrix[:, :12])


@pytest.mark.asyncio
async def test_configuration_and_flush(live, stack, monkeypatch):
    from redis.cluster import key_slot

    from backend.app.feature_store.redis_online_store import CONFIG_KEY

    client, state = live
    assert CONFIG_KEY == "fraud:config:token"
    assert key_slot(CONFIG_KEY.encode()) == key_slot(b"{fraud:config:token}:card:a")
    peer = create_app(stack)
    async with (
        peer.router.lifespan_context(peer),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=peer), base_url="http://peer") as other,
    ):
        first = await scoring.post(other, "cross")
        assert first.status_code == 200 and first.json()["decision"] == "APPROVE"
        a = peer.state.config.current.token
        await scoring.set_rule(client, "FORCE_REVIEW", "REVIEW", 1)
        b = state.config.current.token
        assert a != b and (await scoring.post(other, "rule")).json()["decision"] == "REVIEW"
        version = state.config.current.models.challenger.model_version
        assert (await client.post(f"/v1/models/{version}/promote")).status_code == 200
        c = state.config.current.token
        assert len({a, b, c}) == 3
        assert (await scoring.post(other, "switch")).json()["model_version"] == version
        assert peer.state.config.current.token == c
        await state.store.io.run(state.redis.flushdb())
        await state.store.io.run(state.redis.script_flush())
        commands = []
        execute = state.redis.execute_command

        async def track(name, *args, **kwargs):
            commands.append(name)
            return await execute(name, *args, **kwargs)

        monkeypatch.setattr(state.redis, "execute_command", track)
        replies = await asyncio.gather(*(scoring.post(client, f"reset-{i}") for i in range(6)))
        assert all(r.status_code == 200 and r.json()["model_version"] == version for r in replies)
        assert "SETNX" not in commands and "EVALSHA" in commands
        assert await state.store.io.run(state.redis.get(CONFIG_KEY)) == f"{state.config.current.epoch}:{c}".encode()
        assert 0 < state.config.current.expires - asyncio.get_running_loop().time() <= 5
        await state.shadow.queue.join()
        state.store.breaker._open()
        async with state.db.transaction() as session:
            await session.execute(text("UPDATE risk_rules SET action='BLOCK' WHERE enabled"))
        state.config.current = None
        assert (await scoring.post(client, "safe")).json()["decision"] == "BLOCK"


@pytest.mark.asyncio
async def test_no_connection_during_inference(live, monkeypatch):
    client, state = live
    await scoring.set_rule(client, "FORCE_REVIEW", "REVIEW", 1)
    calls = []
    pool = state.db.engine.pool
    for name in ("predict", "reasons"):
        original = getattr(state.registry, name)

        def measured(role, *args, orig=original, key=name):
            if role == "champion":
                calls.append((key, pool.checkedout()))
            return orig(role, *args)

        monkeypatch.setattr(state.registry, name, measured)
    lookup = state.store.lookup

    async def observe(**kw):
        calls.append(("redis", pool.checkedout()))
        return await lookup(**kw)

    monkeypatch.setattr(state.store, "lookup", observe)
    assert (await scoring.post(client, "scope")).status_code == 200
    assert calls == [("redis", 0), ("predict", 0), ("reasons", 0), ("redis", 0)]


def test_profile_partitions():
    from scripts.benchmark_latency import summarize

    row = {
        "claim": 2,
        "pool_checkout_ms": 1,
        "tx_commit_ms": 2,
        "db_conn_hold_ms": 6,
        "event_loop_lag_ms": 1,
        "shap_ms": 1,
        "server_ms": 10,
    }
    summarize(row, 12)
    assert row["residual_ms"] == 4
    assert row["transport_ms"] == 2
    assert row["total_http_ms"] == 12
    with pytest.raises(KeyError):
        summarize({}, 12)
