import asyncio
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
