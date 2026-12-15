import asyncio
import json
import secrets
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import inspect, text
from sqlalchemy.dialects.postgresql import dialect
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateIndex

from backend.app.core.errors import install_error_handlers
from backend.app.core.idempotency import IdempotencyKeyMiddleware
from backend.app.core.observability import install_observability
from backend.app.db.models import Base
from backend.app.db.session import Database

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "model_versions",
    "risk_rules",
    "transactions",
    "fraud_predictions",
    "shadow_predictions",
    "review_cases",
    "drift_reports",
    "scoring_outbox",
    "consumed_scoring_events",
}


def test_model_metadata():
    assert set(Base.metadata.tables) == TABLES
    outbox = Base.metadata.tables["scoring_outbox"]
    assert not outbox.c.published.nullable and not outbox.c.created_at.nullable
    assert outbox.c.created_at.type.timezone
    pending = next(i for i in outbox.indexes if i.name == "ix_scoring_unpublished")
    assert "(created_at, transaction_id) WHERE NOT published" in str(CreateIndex(pending).compile(dialect=dialect()))
    model = Base.metadata.tables["model_versions"]
    indexes = {index.name: str(CreateIndex(index).compile(dialect=dialect())) for index in model.indexes}
    assert "UNIQUE INDEX model_one_champion" in indexes["model_one_champion"]
    assert "WHERE state = 'CHAMPION'" in indexes["model_one_champion"]
    assert "WHERE state = 'CHALLENGER'" in indexes["model_one_challenger"]


def test_core_http_contract():
    app = FastAPI()
    app.add_middleware(IdempotencyKeyMiddleware)
    install_error_handlers(app)
    install_observability(app)

    class Input(BaseModel):
        amount: float

    @app.post("/v1/scoring")
    async def score(body: Input):
        return {"amount": body.amount}

    @app.get("/conflict")
    async def conflict():
        raise HTTPException(409, "stale version")

    @app.get("/unavailable")
    async def unavailable():
        raise HTTPException(503, "connection details never returned")

    with TestClient(app) as client:
        assert client.post("/v1/scoring", json={"amount": 2}).json()["status"] == 400
        key = {"Idempotency-Key": "idem-test-1"}
        assert (
            client.post("/v1/scoring", content="{", headers={**key, "Content-Type": "application/json"}).status_code
            == 400
        )
        assert client.post("/v1/scoring", headers=[*key.items(), *key.items()], json={}).status_code == 400
        invalid = client.post("/v1/scoring", json={}, headers=key)
        assert invalid.status_code == 422 and invalid.json()["field_errors"][0]["field"] == "amount"
        assert client.post("/v1/scoring", json={"amount": 2}, headers=key).json() == {"amount": 2}
        assert client.get("/conflict").json()["status"] == 409
        busy = client.get("/unavailable")
        assert busy.json()["code"] == "DEPENDENCY_UNAVAILABLE"
        assert "connection details" not in busy.text
        assert "fraud_http_requests_total" in client.get("/metrics").text


@pytest.fixture
def postgres_url(compose_service):
    password = secrets.token_urlsafe(24)
    service = {
        "image": "postgres:17-alpine",
        "mem_limit": "512m",
        "environment": {
            "POSTGRES_USER": "fraud",
            "POSTGRES_DB": "fraud",
            "POSTGRES_PASSWORD": "${WAVE01_TEST_DB_PASSWORD:?}",
        },
        "volumes": ["data:/var/lib/postgresql/data"],
        "healthcheck": {
            "test": ["CMD", "pg_isready", "-h", "127.0.0.1", "-U", "fraud", "-d", "fraud"],
            "interval": "1s",
            "timeout": "3s",
            "retries": 45,
        },
    }
    with compose_service("postgres", 5432, service, variables={"WAVE01_TEST_DB_PASSWORD": password}) as port:
        yield URL.create(
            "postgresql+asyncpg", username="fraud", password=password, host="127.0.0.1", port=port, database="fraud"
        )


@pytest.mark.postgres
def test_live_migrations_and_constraints(postgres_url):
    config = Config(str(ROOT / "backend/alembic.ini"))
    config.attributes["database_url"] = postgres_url

    async def tables():
        db = Database(postgres_url)
        try:
            async with db.engine.connect() as connection:
                return set(await connection.run_sync(lambda conn: inspect(conn).get_table_names())) - {
                    "alembic_version"
                }
        finally:
            await db.dispose()

    command.upgrade(config, "head")
    assert asyncio.run(tables()) == TABLES

    async def check_indexes(expected):
        db = Database(postgres_url)
        try:
            async with db.transaction() as s:
                index = "ix_consumed_scoring_events_consumed_at_event_id_desc"
                assert (await s.scalar(text("SELECT to_regclass(:name) IS NOT NULL"), {"name": index})) is expected
                if expected:
                    await s.execute(
                        text("""
                        INSERT INTO consumed_scoring_events(event_id,transaction_id,payload)
                        SELECT gen_random_uuid(),gen_random_uuid(),'{}' FROM generate_series(1,50000)
                    """)
                    )
                    await s.execute(text("ANALYZE consumed_scoring_events"))
                    plan = (
                        (
                            await s.execute(
                                text("""EXPLAIN SELECT payload FROM consumed_scoring_events
                        ORDER BY consumed_at DESC,event_id DESC LIMIT 10000""")
                            )
                        )
                        .scalars()
                        .all()
                    )
                    print(plan)
                    assert any("Index Scan using " + index in line for line in plan)
        finally:
            await db.dispose()

    asyncio.run(check_indexes(True))
    command.downgrade(config, "0004_stream_sink_and_drift")
    asyncio.run(check_indexes(False))
    command.upgrade(config, "head")
    command.check(config)
    command.downgrade(config, "0003_outbox_publish")
    assert asyncio.run(tables()) == TABLES - {"consumed_scoring_events"}
    command.upgrade(config, "0004_stream_sink_and_drift")
    assert asyncio.run(tables()) == TABLES
    command.downgrade(config, "base")
    assert asyncio.run(tables()) == set()
    command.upgrade(config, "head")
    command.check(config)
    assert asyncio.run(tables()) == TABLES
    print("Alembic upgrade head -> downgrade base -> upgrade head and drift check passed")

    async def constraints():
        db = Database(postgres_url)
        try:
            async with db.transaction() as session:
                model = text(
                    "INSERT INTO model_versions (model_version, state, schema_hash, artifact_uri) "
                    "VALUES (:version, :state, repeat('a',64), 'model.onnx')"
                )
                for state, index in [("CHAMPION", "model_one_champion"), ("CHALLENGER", "model_one_challenger")]:
                    await session.execute(model, {"version": state.lower(), "state": state})
                    with pytest.raises(IntegrityError, match=index):
                        async with session.begin_nested():
                            await session.execute(model, {"version": state.lower() + "-2", "state": state})
                transaction = text(
                    "INSERT INTO transactions (id, external_tx_id, idempotency_key, card_uid, amount, tx_timestamp)"
                    " VALUES (:id, :external, 'idem-1', 'card-1', 10, now())"
                )
                await session.execute(transaction, {"id": uuid4(), "external": "tx-1"})
                with pytest.raises(IntegrityError, match="uq_transactions_idempotency_key"):
                    async with session.begin_nested():
                        await session.execute(transaction, {"id": uuid4(), "external": "tx-2"})
                assert await session.scalar(text("SELECT count(*) FROM transactions")) == 1
        finally:
            await db.dispose()

    asyncio.run(constraints())

    async def check_outbox(upgraded):
        db = Database(postgres_url)
        try:
            async with db.transaction() as session:
                if not upgraded:
                    await session.execute(
                        text(
                            "INSERT INTO scoring_outbox (transaction_id, request_hash, payload, projected) "
                            "SELECT id, repeat('b',64), '{}', true FROM transactions"
                        )
                    )
                row = (await session.execute(text("SELECT * FROM scoring_outbox"))).mappings().one()
                assert row["projected"] is True
                if upgraded:
                    assert row["published"] is False and row["created_at"].tzinfo is not None
                else:
                    assert "published" not in row and "created_at" not in row
        finally:
            await db.dispose()

    command.downgrade(config, "0002_scoring")
    asyncio.run(check_outbox(False))
    command.upgrade(config, "head")
    asyncio.run(check_outbox(True))
    command.check(config)


@pytest.mark.postgres
def test_relay_and_sink(postgres_url):
    from unittest.mock import AsyncMock

    from backend.app.db.models import ScoringOutbox, Transaction
    from backend.app.workers.outbox_relay import relay_batch
    from backend.app.workers.stream_consumer import persist
    from shared.feature_spec import SCHEMA_HASH

    config = Config(str(ROOT / "backend/alembic.ini"))
    config.attributes["database_url"] = postgres_url
    command.upgrade(config, "head")

    async def exercise(db):
        ids = sorted([uuid4(), uuid4()])
        async with db.transaction() as session:
            for i, uid in enumerate(ids):
                session.add(
                    Transaction(
                        id=uid,
                        external_tx_id=str(uid),
                        idempotency_key=str(uid),
                        card_uid="card",
                        amount=10,
                        tx_timestamp=text("now()"),
                    )
                )
                await session.flush()
                score = {
                    "transaction_id": str(uid),
                    "model_version": "model",
                    "calibrated_prob": 0.2,
                    "decision": "REVIEW",
                    "latency_ms": 1.0,
                    "schema_hash": SCHEMA_HASH,
                }
                session.add(ScoringOutbox(transaction_id=uid, request_hash="a" * 64, payload=score, projected=bool(i)))

        async def flags():
            async with db.session() as session:
                return (
                    await session.execute(
                        text("SELECT projected, published FROM scoring_outbox ORDER BY transaction_id")
                    )
                ).all()

        producer = AsyncMock()
        producer.send_and_wait.side_effect = TimeoutError
        with pytest.raises(TimeoutError):
            await relay_batch(db, producer, 1)
        assert await flags() == [(False, False), (True, False)]
        first = producer.send_and_wait.call_args
        assert first.args == ("transactions.scored",)
        assert first.kwargs["key"] == b"card"
        message = json.loads(first.kwargs["value"])
        assert message["event_id"] == message["transaction_id"] == str(ids[0])
        assert "idempotency_key" not in message
        producer.send_and_wait.side_effect = None
        async with db.transaction() as session:
            await session.execute(
                text("SELECT 1 FROM scoring_outbox WHERE transaction_id=:id FOR UPDATE"), {"id": ids[0]}
            )
            async with asyncio.timeout(5):
                assert await relay_batch(db, producer, 2) == 1
        assert await flags() == [(False, False), (True, True)]
        assert await relay_batch(db, producer, 1) == 1
        assert producer.send_and_wait.call_args == first
        assert await relay_batch(db, producer, 1) == 0
        assert await flags() == [(False, True), (True, True)]
        with pytest.raises(ValueError):
            await relay_batch(db, producer, 0)
        with pytest.raises(ValueError):
            await persist(db, {**message, "schema_hash": "0" * 64})
        async with asyncio.TaskGroup() as group:
            for _ in range(20):
                group.create_task(persist(db, message))
        async with db.session() as session:
            row = (
                await session.execute(
                    text("SELECT event_id,transaction_id,observed_label,label_observed_at FROM consumed_scoring_events")
                )
            ).one()
            assert row == (ids[0], ids[0], None, None)
        assert await flags() == [(False, True), (True, True)]
        print("ACK failure retried, locked row skipped, 20 concurrent deliveries -> 1 sink row")

    async def run():
        db = Database(postgres_url)
        try:
            await exercise(db)
        finally:
            await db.dispose()

    asyncio.run(run())


@pytest.mark.postgres
def test_relay_leases(postgres_url):
    from time import perf_counter
    from unittest.mock import AsyncMock

    from backend.app.workers import outbox_relay as relay

    config = Config(str(ROOT / "backend/alembic.ini"))
    config.attributes["database_url"] = postgres_url
    command.upgrade(config, "head")

    async def exercise(db):
        async with db.transaction() as s:
            await s.execute(
                text("""
                WITH tx AS (
                 INSERT INTO transactions (id,external_tx_id,idempotency_key,card_uid,amount,tx_timestamp)
                 SELECT gen_random_uuid(), i::text, i::text,'card',10,now() FROM generate_series(1,10) i RETURNING id
                )
                INSERT INTO scoring_outbox(transaction_id, request_hash, payload)
                SELECT id,repeat('a',64),jsonb_build_object('transaction_id',id) FROM tx
            """)
            )

        started = asyncio.Event()
        ids = []

        async def broker(topic, key, value):
            ids.append(json.loads(value)["event_id"])
            if len(ids) == 1:
                started.set()
                await asyncio.sleep(0.4)
            if len(ids) == 6:
                raise TimeoutError("failed sixth ACK")

        async def publish():
            with pytest.raises(TimeoutError, match="sixth"):
                await relay.relay_batch(db, AsyncMock(send_and_wait=broker), 10)

        async with asyncio.TaskGroup() as group:
            task = group.create_task(publish())
            await asyncio.wait_for(started.wait(), 5)
            start = perf_counter()
            async with db.transaction() as s:
                await s.execute(
                    text("UPDATE scoring_outbox SET projected=true WHERE transaction_id=:id"), {"id": ids[0]}
                )
            elapsed = (perf_counter() - start) * 1000
            print(f"competing transaction {elapsed:.3f} ms during 400ms ACK")
            assert elapsed < 50 and not task.done()
            assert await relay.relay_batch(db, AsyncMock(), 10) == 0

        async with db.session() as s:
            rows = (await s.execute(text("SELECT * FROM scoring_outbox ORDER BY created_at,transaction_id"))).all()
            assert len(rows) == 10
            assert [str(r.transaction_id) for r in rows if r.published] == ids[:5]
            assert all((r.published_at is not None) == r.published for r in rows)
            assert all(r.lease_token is None and r.lease_until is None for r in rows)
            assert [r.projected for r in rows] == [True] + [False] * 9

        old, pending = await relay.claim(db, 10, 60)
        assert len(pending) == 5
        async with db.transaction() as s:
            await s.execute(text("UPDATE scoring_outbox SET lease_until=now()-interval '1 second' WHERE NOT published"))
        new, reclaimed = await relay.claim(db, 10, 60)
        assert new != old and reclaimed == pending
        keys = [row[0] for row in pending]
        assert await relay.finish(db, old, keys[:2], keys[2:]) == 0
        async with db.session() as s:
            assert (
                await s.scalar(
                    text("SELECT count(*) FROM scoring_outbox WHERE lease_token=:new AND NOT published"), {"new": new}
                )
                == 5
            )
        assert await relay.finish(db, new, [], keys) == 0
        assert await relay.relay_batch(db, AsyncMock(), 10) == 5
        print("ACK 5/10, released 5, zombie overwrites=0, retry=5")

    async def run():
        db = Database(postgres_url)
        try:
            await exercise(db)
        finally:
            await db.dispose()

    asyncio.run(run())
