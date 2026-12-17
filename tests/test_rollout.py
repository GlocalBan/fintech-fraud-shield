"""Release integration checks with real PostgreSQL, Redis and application lifespans."""

import asyncio
import json
import shutil
import threading

import httpx
import pytest
import pytest_asyncio
import test_scoring_acid_and_locks as scoring
from sqlalchemy import text

from backend.app.core.config import Settings
from backend.app.db.session import Database
from backend.app.main import create_app

stack = scoring.stack
live = scoring.live


def test_pool_settings(monkeypatch):
    cfg = Settings()
    assert (cfg.db_pool_size, cfg.db_max_overflow) == (12, 12)
    assert (cfg.redis_connect_timeout_ms, cfg.redis_op_timeout_ms) == (25, 50)
    assert (cfg.failure_threshold, cfg.recovery_timeout_sec) == (5, 5.0)
    monkeypatch.setenv("FRAUD_DB_POOL_SIZE", "13")
    assert Settings().db_pool_size == 13
    monkeypatch.setenv("FRAUD_DB_MAX_OVERFLOW", "87")
    with pytest.raises(ValueError):
        Settings()


@pytest.mark.asyncio
async def test_burst(live, monkeypatch):
    client, state = live
    pool = state.db.engine.pool
    assert pool.size() == 12 and pool._max_overflow == 12
    assert state.redis.connection_pool.max_connections >= 64
    breaker = state.store.breaker
    assert (breaker.timeout, breaker.threshold, breaker.recovery) == (0.05, 5, 5.0)
    seen = set()
    main = threading.get_ident()

    def watch(name):
        original = getattr(state.registry, name)

        def wrapped(*args):
            assert threading.get_ident() != main
            seen.add(name)
            return original(*args)

        monkeypatch.setattr(state.registry, name, wrapped)

    watch("predict")
    watch("reasons")
    await scoring.set_rule(client, "FORCE_REVIEW", "REVIEW", 200)
    replies = await asyncio.gather(*(scoring.post(client, f"burst-{i}", 250) for i in range(25)))
    assert all(r.status_code == 200 and r.headers["X-Fraud-Degraded-Mode"] == "false" for r in replies)
    assert seen == {"predict", "reasons"} and breaker.state == "CLOSED"
    await state.shadow.queue.join()
    assert await scoring.counts(state) == (25, 25, 25, 25, 25)


async def versions(state):
    async with state.db.session() as session:
        return (
            await session.execute(
                text("SELECT model_version,state,artifact_uri FROM model_versions ORDER BY model_version")
            )
        ).all()


@pytest_asyncio.fixture
async def upgrade(stack, tmp_path):
    # Start the old bundle, then boot the release against its unchanged database.
    src = stack.model_artifacts_dir
    old = tmp_path / "rc1"
    shutil.copytree(src, old)
    meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    meta.pop("blend_v20", None)
    meta.pop("release_v20", None)
    (old / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    db = Database(stack.database_url.get_secret_value())
    try:
        async with db.transaction() as session:
            await session.execute(text("TRUNCATE transactions, model_versions, risk_rules CASCADE"))
    finally:
        await db.dispose()
    app = create_app(stack.model_copy(update={"model_artifacts_dir": old}))
    async with app.router.lifespan_context(app):
        assert app.state.error is None
        prior = await versions(app.state)
        baseline = next(row for row in prior if row.state == "CHAMPION")
        assert baseline.model_version.startswith("LightGBM-")
    return stack, baseline


@pytest.mark.asyncio
async def test_upgrade(upgrade):
    settings, baseline = upgrade
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        rows = await versions(app.state)
        assert len(rows) == 4
        assert (baseline.model_version, "RETIRED", baseline.artifact_uri) in rows
        assert next(r for r in rows if r.state == "CHAMPION").artifact_uri == app.state.registry.uris["champion"]
        assert next(r for r in rows if r.state == "CHALLENGER").artifact_uri == baseline.artifact_uri


@pytest.mark.asyncio
async def test_concurrent_restart(upgrade):
    settings, _ = upgrade

    async def boot():
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            assert app.state.error is None
            return await versions(app.state)

    a, b = await asyncio.gather(boot(), boot())
    assert len(a) == 4 and a == b == await boot()


@pytest.mark.asyncio
async def test_rollback_restart(upgrade):
    settings, baseline = upgrade
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        version = next(r.model_version for r in await versions(app.state) if r.state == "CHALLENGER")
        assert (
            await client.post(
                f"/v1/models/{version}/rollback", headers={"X-Admin-Token": settings.admin_token.get_secret_value()}
            )
        ).status_code == 200
        reverted = await versions(app.state)
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        assert reverted == await versions(app.state)
        assert (version, "CHAMPION", baseline.artifact_uri) in reverted
        result = (await scoring.post(client, "rollback-rc1")).json()
        assert result["model_version"] == version
        assert result["calibrated_prob"] == pytest.approx(0.016520844882797335, abs=1e-7)
