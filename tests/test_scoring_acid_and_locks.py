"""PR-06 acceptance drills over real PostgreSQL, Redis and the ASGI transport."""

import asyncio
import json
import secrets
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
import yaml
from alembic import command
from alembic.config import Config
from jsonschema import Draft202012Validator
from redis.exceptions import RedisError
from referencing import Registry
from referencing.jsonschema import DRAFT202012
from sqlalchemy import event, text
from sqlalchemy.engine import URL

from backend.app.core.config import Settings
from backend.app.db.session import Database
from backend.app.main import create_app

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://contracts.invalid/"
SPEC = yaml.safe_load((ROOT / "contracts/openapi.yaml").read_text(encoding="utf-8"))
resources = Registry().with_resource(BASE + "openapi.yaml", DRAFT202012.create_resource(SPEC))
for filename in ("decision-policy.json", "feature-contract.json"):
    schema = json.loads((ROOT / "contracts" / filename).read_text(encoding="utf-8"))
    resources = resources.with_resource(BASE + filename, DRAFT202012.create_resource(schema))


def check(response, method, path, status):
    assert response.status_code == status, response.text[:250]
    target = SPEC["paths"][path][method]["responses"][str(status)]
    if "$ref" in target:
        target = SPEC["components"]["responses"][target["$ref"].split("/")[-1]]
    ref = target["content"]["application/json"]["schema"]["$ref"]
    Draft202012Validator({"$ref": BASE + "openapi.yaml" + ref}, registry=resources).validate(response.json())
    return response.json()


@pytest.fixture(scope="module")
def stack(compose_stack):
    with scoring_stack(compose_stack) as settings:
        yield settings


@contextmanager
def scoring_stack(compose_stack):
    secret = secrets.token_urlsafe(24)
    services = {
        "postgres": (
            5432,
            {
                "image": "postgres:17-alpine",
                "mem_limit": "512m",
                "environment": {
                    "POSTGRES_USER": "fraud",
                    "POSTGRES_DB": "fraud",
                    "POSTGRES_PASSWORD": "${TEST_DB_PASSWORD:?}",
                },
                "healthcheck": {
                    "test": ["CMD", "pg_isready", "-U", "fraud", "-d", "fraud"],
                    "interval": "1s",
                    "timeout": "3s",
                    "retries": 30,
                },
            },
        ),
        "redis": (
            6379,
            {
                "image": "redis:7-alpine",
                "mem_limit": "256m",
                "healthcheck": {"test": ["CMD", "redis-cli", "ping"], "interval": "1s", "timeout": "3s", "retries": 30},
            },
        ),
    }
    with compose_stack(services, variables={"TEST_DB_PASSWORD": secret}) as ports:
        url = URL.create(
            "postgresql+asyncpg",
            username="fraud",
            password=secret,
            host="127.0.0.1",
            port=ports["postgres"],
            database="fraud",
        )
        config = Config(str(ROOT / "backend/alembic.ini"))
        config.attributes["database_url"] = url
        command.upgrade(config, "head")
        yield Settings(
            admin_token=secrets.token_hex(24),
            database_url=url.render_as_string(hide_password=False),
            redis_url=f"redis://127.0.0.1:{ports['redis']}/0",
            model_artifacts_dir=ROOT / "ml/artifacts/v20/runtime",
        )


@pytest_asyncio.fixture
async def live(stack):
    db = Database(stack.database_url.get_secret_value())
    try:
        async with db.transaction() as session:
            await session.execute(text("TRUNCATE transactions,model_versions,risk_rules CASCADE"))
    finally:
        await db.dispose()
    app = create_app(stack)
    async with (
        asyncio.timeout(180),
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"X-Admin-Token": stack.admin_token.get_secret_value()},
        ) as client,
    ):
        assert (await client.get("/readyz")).status_code == 200
        state = app.state
        await state.store.io.run(state.redis.flushdb())
        yield client, state
    assert state.shadow.worker.done()


def body(tx, amount=120):
    return {
        "external_tx_id": tx,
        "amount": amount,
        "card_uid": "card_" + tx,
        "tx_timestamp": "2026-12-01T11:00:00Z",
        "features": {
            "TransactionAmt": amount,
            "ProductCD": "W",
            "card1": 2001,
            "addr1": 110,
            "P_emaildomain": "gmail.com",
        },
    }


def post(client, tx, amount=120, key=None):
    return client.post("/v1/scoring", json=body(tx, amount), headers={"Idempotency-Key": key or "key-" + tx})


async def set_rule(client, key, action, minimum):
    payload = {
        "rule_id": key,
        "priority": 1 if action == "BLOCK" else 2,
        "action": action,
        "enabled": True,
        "all": [{"field": "amount", "op": "gte", "value": minimum}],
    }
    response = await client.put("/v1/rules/" + key, json=payload)
    assert check(response, "put", "/v1/rules/{rule_id}", 200) == payload


async def counts(state):
    async with state.db.session() as session:
        return tuple(
            (
                await session.execute(
                    text("""SELECT
            (SELECT count(*) FROM transactions),(SELECT count(*) FROM fraud_predictions),
            (SELECT count(*) FROM review_cases),(SELECT count(*) FROM scoring_outbox),
            (SELECT count(*) FROM shadow_predictions)""")
                )
            ).one()
        )


async def race(factory):
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(factory()) for _ in range(20)]
    return [t.result() for t in tasks]


@pytest.mark.asyncio
async def test_idempotency(live):
    client, state = live
    await set_rule(client, "FORCE_REVIEW", "REVIEW", 100)
    isolation_changes = []
    savepoints = []

    @event.listens_for(state.db.engine.sync_engine, "before_cursor_execute")
    def observe_retry(conn, cursor, sql, params, context, many):
        if sql.startswith("SAVEPOINT "):
            savepoints.append(sql)

    @event.listens_for(state.db.engine.sync_engine, "set_connection_execution_options")
    def track_isolation(connection, options):
        if "isolation_level" in options:
            isolation_changes.append(options["isolation_level"])

    try:
        replies = await race(lambda: post(client, "same"))
    finally:
        event.remove(state.db.engine.sync_engine, "set_connection_execution_options", track_isolation)
        event.remove(state.db.engine.sync_engine, "before_cursor_execute", observe_retry)
    assert isolation_changes == []
    assert len(savepoints) == 19
    await state.projection_batcher.flush()
    async with state.db.session() as session:
        assert (
            await session.scalar(text("SELECT deadlocks FROM pg_stat_database WHERE datname=current_database()")) == 0
        )
        assert (await session.execute(text("SELECT projected, published FROM scoring_outbox"))).one() == (True, False)
    for response in replies:
        assert check(response, "post", "/v1/scoring", 200)["decision"] == "REVIEW"
    assert len({r.content for r in replies}) == 1
    await state.shadow.queue.join()
    assert await counts(state) == (1, 1, 1, 1, 1)
    assert await state.store.io.run(state.redis.zcard("{fraud:config:token}:card:card_same")) == 1
    check(await post(client, "same", 121), "post", "/v1/scoring", 409)
    check(await post(client, "same", key="other"), "post", "/v1/scoring", 409)
    check(await post(client, "different", key="key-same"), "post", "/v1/scoring", 409)
    assert await counts(state) == (1, 1, 1, 1, 1)
    print("Idempotency 20 identical 200, tx/pred/case/event/shadow=1/1/1/1/1, Redis=1, 19 SAVEPOINTs, 0 deadlocks")


@pytest.mark.asyncio
async def test_case_lock(live):
    client, state = live
    await set_rule(client, "HARD_BLOCK", "BLOCK", 0)
    check(await post(client, "lock"), "post", "/v1/scoring", 200)
    page = check(await client.get("/v1/cases"), "get", "/v1/cases", 200)
    case = page["items"][0]
    assert case["state"] == "OPEN" and case["version"] == 1 and len(case["top_reasons"]) == 3
    url = "/v1/cases/" + case["case_id"]
    change = {"event": "resolve", "expected_version": 1}
    path = "/v1/cases/{case_id}"
    check(await client.patch(url, json=change), "patch", path, 409)
    # A version-1 imported IN_REVIEW fixture exercises resolve. OPEN requires claim first.
    async with state.db.transaction() as session:
        await session.execute(text("UPDATE review_cases SET state='IN_REVIEW'"))
    replies = await race(lambda: client.patch(url, json=change))
    assert Counter(r.status_code for r in replies) == {200: 1, 409: 19}
    for r in replies:
        check(r, "patch", path, r.status_code)
    async with state.db.session() as session:
        assert tuple((await session.execute(text("SELECT state,version FROM review_cases"))).one()) == ("RESOLVED", 2)
    print("Resolve v1 20 requests -> 1x200 19x409 RESOLVED v2")


@pytest.mark.asyncio
@pytest.mark.parametrize("table", ["transactions", "fraud_predictions"])
async def test_mid_transaction_rollback(live, table):
    client, state = live
    await set_rule(client, "FORCE_REVIEW", "REVIEW", 0)
    async with state.db.transaction() as session:
        await session.execute(
            text("""CREATE OR REPLACE FUNCTION fail_insert() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN RAISE EXCEPTION 'controlled failure'; END $$""")
        )
        await session.execute(
            text(f"CREATE TRIGGER injected AFTER INSERT ON {table} FOR EACH ROW EXECUTE FUNCTION fail_insert()")
        )
    try:
        check(await post(client, "rollback"), "post", "/v1/scoring", 503)
        assert await counts(state) == (0, 0, 0, 0, 0)
        assert await state.store.io.run(state.redis.keys("*")) == [b"fraud:config:token"]
        print("Rollback after", table, "0 orphans")
    finally:
        async with state.db.transaction() as session:
            await session.execute(text(f"DROP TRIGGER injected ON {table}"))


@pytest.mark.asyncio
async def test_projection_repair(live, monkeypatch):
    client, state = live
    original = state.store.lookup

    async def offline(**kw):
        if not kw.get("read_only"):
            raise RedisError("injected")
        return await original(**kw)

    with monkeypatch.context() as patch:
        patch.setattr(state.store, "lookup", offline)
        response = await post(client, "pending")
        check(response, "post", "/v1/scoring", 200)
        assert response.headers["X-Fraud-Degraded-Mode"] == "true"
        await state.projection_batcher.flush()
        async with state.db.session() as session:
            assert (
                await session.execute(text("SELECT projected,payload->'_policy'->'degraded_mode' FROM scoring_outbox"))
            ).one() == (False, True)
    assert (await counts(state))[:2] == (1, 1)
    check(await post(client, "pending"), "post", "/v1/scoring", 200)
    assert await state.store.io.run(state.redis.zcard("{fraud:config:token}:card:card_pending")) == 1
    assert (await counts(state))[:2] == (1, 1)


@pytest.mark.asyncio
async def test_shadow_isolation(live, monkeypatch, caplog):
    client, state = live
    original = state.registry.predict
    check(await post(client, "healthy"), "post", "/v1/scoring", 200)
    await state.shadow.queue.join()
    assert (await counts(state))[-1] == 1
    before = state.shadow_errors._value.get()

    def broken(role, row):
        if role == "challenger":
            raise RuntimeError("sensitive-payload")
        return original(role, row)

    monkeypatch.setattr(state.registry, "predict", broken)
    check(await post(client, "broken"), "post", "/v1/scoring", 200)
    await state.shadow.queue.join()
    assert state.shadow_errors._value.get() == before + 1
    assert "shadow_score_failed" in caplog.text and "sensitive-payload" not in caplog.text

    def slow(role, row):
        if role == "challenger":
            time.sleep(5)
        return original(role, row)

    monkeypatch.setattr(state.registry, "predict", slow)
    start = time.perf_counter()
    check(await post(client, "slow"), "post", "/v1/scoring", 200)
    ms = (time.perf_counter() - start) * 1000
    assert ms < 1000
    await state.shadow.queue.join()
    assert state.shadow_errors._value.get() == before + 2
    assert (await counts(state))[-1] == 1
    assert "fraud_shadow_errors_total 2.0" in (await client.get("/metrics")).text
    print(f"Shadow error + 5s delay -> 200 primary {ms:.3f} ms, errors=2 healthy=1")


@pytest.mark.asyncio
async def test_active_cache_epoch(live):
    client, state = live
    registry = state.registry
    first = check(await post(client, "epoch-0"), "post", "/v1/scoring", 200)
    cached = registry.active_snapshot
    assert cached.champion.model_version == first["model_version"]
    assert (await post(client, "epoch-1")).status_code == 200
    assert registry.active_snapshot is cached
    version = cached.challenger.model_version
    assert (await client.post("/v1/models/bad/promote")).status_code == 409
    assert registry.active_snapshot is cached
    result = await client.post(f"/v1/models/{version}/promote")
    assert result.status_code == 200 and registry.active_snapshot is None
    assert (await post(client, "epoch-2")).json()["model_version"] == version
    rollback = result.json()["challenger"]["model_version"]
    assert (await client.post(f"/v1/models/{rollback}/rollback")).status_code == 200
    assert registry.active_snapshot is None
    # Simulate another serving process still holding its previous snapshot.
    registry.active_snapshot = cached
    assert (await post(client, "epoch-3")).json()["model_version"] == rollback
    assert registry.active_snapshot is not cached


@pytest.mark.asyncio
async def test_lua_preload_and_noscript(live, monkeypatch):
    client, state = live
    check(await post(client, "prime-script"), "post", "/v1/scoring", 200)
    redis = state.redis
    assert await state.store.io.run(redis.script_exists(state.store._script.sha)) == [True]
    await state.store.io.run(redis.script_flush())
    await state.store.preload()
    assert await state.store.io.run(redis.script_exists(state.store._script.sha)) == [True]
    commands = []
    execute = redis.execute_command

    async def tracked(command, *args, **kwargs):
        commands.append(command)
        return await execute(command, *args, **kwargs)

    monkeypatch.setattr(redis, "execute_command", tracked)
    check(await post(client, "lua-warm"), "post", "/v1/scoring", 200)
    assert commands == ["EVALSHA", "EVALSHA"]
    await state.store.io.run(redis.script_flush())
    commands.clear()
    check(await post(client, "lua-cold"), "post", "/v1/scoring", 200)
    assert commands == ["EVALSHA", "SCRIPT LOAD", "EVALSHA", "EVALSHA"]
    assert await state.store.io.run(redis.zcard("{fraud:config:token}:card:card_lua-cold")) == 1


@pytest.mark.asyncio
async def test_scoring_round_trips_and_wal(live, monkeypatch):
    client, state = live
    engine = state.db.engine.sync_engine
    async with state.db.transaction() as session:
        await session.execute(
            text("""CREATE FUNCTION require_durability() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
          IF current_setting('synchronous_commit') <> 'on' THEN
            RAISE EXCEPTION 'TX1 durability changed';
          END IF;
          RETURN NEW;
        END $$""")
        )
        await session.execute(
            text("""CREATE TRIGGER require_durability BEFORE INSERT ON scoring_outbox
            FOR EACH ROW EXECUTE FUNCTION require_durability()""")
        )
    try:
        check(await post(client, "prime"), "post", "/v1/scoring", 200)
        await state.shadow.queue.join()
        statements, pings = [], []
        ping = engine.dialect.do_ping

        def observe_ping(conn):
            pings.append(True)
            return ping(conn)

        monkeypatch.setattr(engine.dialect, "do_ping", observe_ping)

        @event.listens_for(engine, "before_cursor_execute")
        def record(conn, cursor, sql, *args):
            if asyncio.current_task() not in (state.shadow.worker, state.projection_batcher.worker):
                statements.append(sql)

        try:
            check(await post(client, "durable"), "post", "/v1/scoring", 200)
            await state.shadow.queue.join()
        finally:
            event.remove(engine, "before_cursor_execute", record)
        assert not pings
        assert len(statements) == 2
        assert [s.split()[0] for s in statements] == ["SELECT", "WITH"]
        assert "SELECT 1" not in " ".join(statements)
        assert "risk_rules" not in " ".join(statements) and "xmin" not in " ".join(statements)
        assert "model_versions.artifact_uri" not in " ".join(statements)
        assert "pg_advisory_xact_lock" in statements[-1]
        await state.projection_batcher.flush()
        async with state.db.session() as session:
            assert (await session.execute(text("SHOW synchronous_commit"))).scalar_one() == "on"
            assert (
                await session.execute(text("SELECT count(*) FROM scoring_outbox WHERE projected"))
            ).scalar_one() == 2
        print("TX1 synchronous_commit=on, hot SQL=2, pings=0, projected=2")
    finally:
        async with state.db.transaction() as session:
            await session.execute(text("DROP TRIGGER require_durability ON scoring_outbox"))
            await session.execute(text("DROP FUNCTION require_durability()"))


@pytest.mark.asyncio
async def test_policy_sql_and_shadow(live, monkeypatch):
    client, state = live
    monkeypatch.setattr(state.registry, "predict", lambda role, row: 0.1 if role == "champion" else 0.9)
    engine = state.db.engine.sync_engine
    for name, amount, expected, shadow in (
        ("tiny", 5, "APPROVE", "BLOCK"),
        ("large", 100, "REVIEW", "BLOCK"),
        ("forced", 101, "BLOCK", "BLOCK"),
    ):
        if name == "forced":
            await set_rule(client, "HARD_BLOCK", "BLOCK", 101)
        statements = []

        def count(conn, cursor, sql, *args, statements=statements):
            if asyncio.current_task() is not state.shadow.worker:
                statements.append(sql)

        event.listen(engine, "before_cursor_execute", count)
        try:
            response = check(await post(client, name, amount), "post", "/v1/scoring", 200)
        finally:
            event.remove(engine, "before_cursor_execute", count)
        assert 0 < len(statements) <= 5
        print(name, len(statements), "hot SQL")
        assert response["decision"] == expected
        await state.shadow.queue.join()
        async with state.db.session() as session:
            payload = await session.scalar(
                text("SELECT payload FROM scoring_outbox WHERE transaction_id=:id"), {"id": response["transaction_id"]}
            )
        assert payload["_policy"]["policy_version"] == payload["_shadow"]["policy_version"] == "1.1"
        assert payload["_policy"]["model_action"] == ("APPROVE" if name == "tiny" else "REVIEW")
        assert payload["_shadow"]["model_action"] == shadow
        assert payload["_policy"]["rule_id"] == ("HARD_BLOCK" if name == "forced" else None)
        assert check(await post(client, name, amount), "post", "/v1/scoring", 200) == response


@pytest.mark.asyncio
async def test_model_lifecycle(live):
    client, state = live
    models = (await client.get("/v1/models")).json()
    initial = next(m for m in models if m["state"] == "CHAMPION")
    candidate = next(m for m in models if m["state"] == "CHALLENGER")
    url = "/v1/models/" + candidate["model_version"] + "/promote"
    r = await client.post(url)
    assert r.status_code == 200
    assert (await client.post(url)).status_code == 409
    current = check(await post(client, "after"), "post", "/v1/scoring", 200)
    assert current["model_version"] == candidate["model_version"]
    assert current["calibrated_prob"] == pytest.approx(0.01088451429076442, abs=1e-7)
    replacement = r.json()["challenger"]["model_version"]
    restored = await client.post("/v1/models/" + replacement + "/rollback")
    assert restored.status_code == 200 and restored.json()["champion"]["model_version"] == replacement
    assert (await client.post("/v1/models/" + initial["model_version"] + "/promote")).status_code == 409
    async with state.db.transaction() as session:
        await session.execute(
            text("UPDATE model_versions SET threshold_review=.001,threshold_block=.01 WHERE state='CHAMPION'")
        )
    assert check(await post(client, "custom"), "post", "/v1/scoring", 200)["decision"] == "APPROVE"
    async with state.db.transaction() as session:
        await session.execute(text("UPDATE model_versions SET schema_hash=repeat('0',64) WHERE state='CHAMPION'"))
    check(await post(client, "bad-schema"), "post", "/v1/scoring", 503)
    assert (await client.get("/readyz")).status_code == 503
    print("Promotion, rollback, legacy threshold isolation and schema gate passed")


@pytest.mark.asyncio
async def test_scoring_conformance(live):
    """Functional smoke. Run scripts/benchmark_latency.py for the p95 gate."""
    client, state = live
    check(await client.post("/v1/scoring", json=body("test")), "post", "/v1/scoring", 400)
    for bad in ("NaN", "Infinity", -1, 1.001, True):
        check(await post(client, "bad", bad), "post", "/v1/scoring", 422)
    for param in ("limit", "page"):
        for bad in ["0", "-1", "3.0", "NaN", "Infinity", "100001"]:
            check(await client.get("/v1/cases", params={param: bad}), "get", "/v1/cases", 400)
    check(await client.get("/v1/cases?limit=101"), "get", "/v1/cases", 400)
    await set_rule(client, "FORCE_REVIEW", "REVIEW", 200)
    await set_rule(client, "HARD_BLOCK", "BLOCK", 300)
    rules = check(await client.get("/v1/rules"), "get", "/v1/rules", 200)
    assert rules[0]["rule_id"] == "HARD_BLOCK"
    check(await client.put("/v1/rules/wrong", json=rules[0]), "put", "/v1/rules/{rule_id}", 422)
    for action, amount in [("APPROVE", 120), ("REVIEW", 200), ("BLOCK", 300)]:
        for i in range(33):
            response = await post(client, f"{action}-{i}", amount)
            assert check(response, "post", "/v1/scoring", 200)["decision"] == action
    assert len(check(await client.get("/v1/cases?limit=10"), "get", "/v1/cases", 200)["items"]) == 10
    assert (await counts(state))[:4] == (99, 99, 66, 99)


@pytest.mark.asyncio
async def test_shadow_db_failure(live):
    client, state = live
    async with state.db.transaction() as session:
        await session.execute(text("ALTER TABLE shadow_predictions ADD CONSTRAINT fail_shadow CHECK(false) NOT VALID"))
    try:
        check(await post(client, "shadow-db"), "post", "/v1/scoring", 200)
        await state.shadow.queue.join()
        assert state.shadow_errors._value.get() == 1
        assert await counts(state) == (1, 1, 0, 1, 0)
        print("Shadow SQL error isolated, 1 primary prediction, error metric=1")
    finally:
        async with state.db.transaction() as session:
            await session.execute(text("ALTER TABLE shadow_predictions DROP CONSTRAINT fail_shadow"))


@pytest.mark.asyncio
async def test_missing_projection_and_claim(live):
    client, state = live
    check(await post(client, "previous"), "post", "/v1/scoring", 200)
    await state.store.io.run(state.redis.flushdb())
    rule = {
        "rule_id": "velocity",
        "action": "REVIEW",
        "priority": 1,
        "enabled": True,
        "all": [{"field": "card_tx_count_1h", "op": "gte", "value": 1}],
    }
    check(await client.put("/v1/rules/velocity", json=rule), "put", "/v1/rules/{rule_id}", 200)
    payload = {**body("later"), "card_uid": "card_previous", "tx_timestamp": "2026-12-01T11:00:01Z"}
    r = await client.post("/v1/scoring", json=payload, headers={"Idempotency-Key": "later"})
    assert check(r, "post", "/v1/scoring", 200)["decision"] == "REVIEW"
    assert await state.store.io.run(state.redis.zcard("{fraud:config:token}:card:card_previous")) == 2
    item = check(await client.get("/v1/cases"), "get", "/v1/cases", 200)["items"][0]
    path = "/v1/cases/" + item["case_id"]
    replies = await race(lambda: client.patch(path, json={"event": "claim", "expected_version": 1}))
    assert Counter(r.status_code for r in replies) == {200: 1, 409: 19}
    response = await client.patch(path, json={"event": "resolve", "expected_version": 2})
    assert check(response, "patch", "/v1/cases/{case_id}", 200)["version"] == 3
    print("History recovered after Redis reset, claim v1 -> resolve v2 -> RESOLVED v3")
