import asyncio
import json
import os
import secrets
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import inspect, text
from sqlalchemy.dialects.postgresql import dialect
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateIndex

from backend.app.core.config import Settings
from backend.app.db.models import Base
from backend.app.db.session import Database
from backend.app.main import create_app

COMMAND_TIMEOUT_SEC = 180
ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "model_versions",
    "risk_rules",
    "transactions",
    "fraud_predictions",
    "shadow_predictions",
    "review_cases",
    "drift_reports",
}


def test_model_metadata():
    assert set(Base.metadata.tables) == TABLES
    model = Base.metadata.tables["model_versions"]
    indexes = {index.name: str(CreateIndex(index).compile(dialect=dialect())) for index in model.indexes}
    assert "UNIQUE INDEX model_one_champion" in indexes["model_one_champion"]
    assert "WHERE state = 'CHAMPION'" in indexes["model_one_champion"]
    assert "WHERE state = 'CHALLENGER'" in indexes["model_one_challenger"]


def test_core_http_contract():
    app = create_app(Settings())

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


def docker(*args, env=None, document=None, check=True):
    process = subprocess.Popen(
        ["docker", *args],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
    )
    try:
        stdout, stderr = process.communicate(document, timeout=COMMAND_TIMEOUT_SEC)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    if check and process.returncode:
        pytest.fail(f"docker {' '.join(args)} exit={process.returncode}: {stderr}")
    return process.returncode, stdout, stderr


@pytest.fixture
def postgres_url():
    exit_code, version, error = docker("info", "--format", "{{.ServerVersion}}", check=False)
    if exit_code:
        pytest.skip(f"NOT_VERIFIED (Docker daemon unavailable, exit={exit_code}): {error.strip()}")
    project = f"fraud-wave01-{uuid4().hex[:12]}"
    password = secrets.token_urlsafe(24)
    env = {
        **os.environ,
        "COMPOSE_PROJECT_NAME": project,
        "COMPOSE_DISABLE_ENV_FILE": "1",
        "WAVE01_TEST_DB_PASSWORD": password,
    }
    document = json.dumps(
        {
            "services": {
                "postgres": {
                    "image": "postgres:17-alpine",
                    "mem_limit": "512m",
                    "ports": [{"target": 5432, "host_ip": "127.0.0.1"}],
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
            },
            "volumes": {"data": {}},
        }
    )

    def compose(*args, check=True):
        return docker("compose", "-f", "-", *args, env=env, document=document, check=check)

    try:
        result, _, _ = compose("up", "-d", "--wait", "--wait-timeout", "90")
        print(f"Docker {version.strip()}, isolated PostgreSQL up exit={result}")
        _, address, _ = compose("port", "postgres", "5432")
        assert address.startswith("127.0.0.1:")
        yield URL.create(
            "postgresql+asyncpg",
            username="fraud",
            password=password,
            host="127.0.0.1",
            port=int(address.strip().rsplit(":", 1)[1]),
            database="fraud",
        )
    finally:
        down, _, error = compose("down", "--volumes", "--remove-orphans", check=False)
        label = f"label=com.docker.compose.project={project}"
        leftovers = {
            kind: docker(*args, "--filter", label, "--quiet")[1].split()
            for kind, args in (
                ("containers", ("ps", "--all")),
                ("volumes", ("volume", "ls")),
                ("networks", ("network", "ls")),
            )
        }
        print(f"Compose down exit={down}, leftovers={ {kind: len(ids) for kind, ids in leftovers.items()} }")
        assert down == 0 and not any(leftovers.values()), error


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
