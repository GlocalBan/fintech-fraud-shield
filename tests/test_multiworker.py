import asyncio

import pytest
import test_scoring_acid_and_locks as scoring
from prometheus_client.parser import text_string_to_metric_families
from sqlalchemy import text

from backend.app.core.config import Settings
from backend.app.db.session import Database
from backend.app.main import create_app
from scripts.verify_compose import RELEASE, compose

stack = scoring.stack
live = scoring.live


def test_worker_budget():
    from backend.app.core.config import validate_pool_budget

    assert validate_pool_budget(3, 12, 12) == 72
    assert validate_pool_budget(4, 10, 10) == 80
    for args in ((4, 12, 12), (1, 1, 80), (0, 10, 10), (1, 0, 0), (1, 2, -1)):
        with pytest.raises(ValueError):
            validate_pool_budget(*args)
    with pytest.raises(ValueError):
        Settings(uvicorn_workers=4, db_pool_size=12, db_max_overflow=12)


def test_release_workers():
    import json

    service = json.loads(compose(RELEASE, ["--format", "json"]))["services"]["backend"]
    cmd = service["command"]
    assert cmd[cmd.index("--workers") + 1] == "3"
    assert service["environment"]["PROMETHEUS_MULTIPROC_DIR"].startswith("/tmp/")
    assert service["environment"]["FRAUD_UVICORN_WORKERS"] == "3"


@pytest.mark.asyncio
async def test_three_workers_start(stack):
    from backend.app.services.model_service import sync_active_bundle_registry

    assert callable(sync_active_bundle_registry)
    db = Database(stack.database_url.get_secret_value())
    try:
        async with db.transaction() as session:
            await session.execute(text("TRUNCATE transactions, model_versions, risk_rules CASCADE"))

        async def start():
            app = create_app(stack)
            async with app.router.lifespan_context(app):
                assert app.state.error is None
                async with app.state.db.session() as session:
                    return (
                        await session.execute(text("SELECT state,model_version FROM model_versions ORDER BY state"))
                    ).all()

        snapshots = await asyncio.gather(*(start() for _ in range(3)))
        assert snapshots[0] == snapshots[1] == snapshots[2]
        assert [row.state for row in snapshots[0]] == ["CHALLENGER", "CHAMPION"]
    finally:
        await db.dispose()


@pytest.mark.asyncio
async def test_live_metrics(live):
    client, state = live
    assert (await scoring.post(client, "metrics")).status_code == 200
    state.store.breaker._open()
    assert (await scoring.post(client, "degraded", 250)).status_code == 200
    response = await client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
    samples = [s for family in text_string_to_metric_families(response.text) for s in family.samples]
    requests = [s for s in samples if s.name == "fraud_scoring_requests_total"]
    assert sum(s.value for s in requests) == 2
    assert any(s.labels == {"decision": "REVIEW", "degraded": "true"} and s.value == 1 for s in requests)
    values = {s.name: s.value for s in samples}
    assert values["fraud_scoring_duration_seconds_count"] == values["fraud_venn_abers_interval_width_count"] == 2
    assert values["fraud_scoring_duration_seconds_sum"] > 0 and values["fraud_redis_circuit_breaker_state"] == 1
    assert values["fraud_queue_lambda"] == 0
    assert any(
        s.name == "fraud_scoring_duration_seconds_bucket" and s.labels["le"] == "+Inf" and s.value == 2 for s in samples
    )
