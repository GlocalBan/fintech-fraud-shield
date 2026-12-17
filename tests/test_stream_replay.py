"""Replay an acknowledged Kafka record whose SQL publication was rolled back."""

import asyncio
import json
import os
import secrets
import socket
from unittest.mock import AsyncMock

import httpx
import pytest
import yaml
from aiokafka import AIOKafkaProducer
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.engine import URL

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.workers.outbox_relay import relay_batch
from backend.app.workers.stream_consumer import consume_one, subscriber
from shared.feature_spec import ROOT


@pytest.fixture
def streaming(compose_stack, admin_token):
    base = yaml.safe_load((ROOT / "infra/docker-compose.yml").read_text(encoding="utf-8"))["services"]
    services = {}
    for name, port in (("postgres", 5432), ("redis", 6379), ("redpanda", 9092)):
        config = base[name]
        config.pop("volumes")
        config.pop("profiles")
        services[name] = (port, config)
    # Kafka metadata must advertise the host-side port, not the Compose DNS name.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        published = sock.getsockname()[1]
    broker = base["redpanda"]
    broker["ports"] = [{"target": 9092, "host_ip": "127.0.0.1", "published": str(published)}]
    broker["command"][-1] = f"PLAINTEXT://127.0.0.1:{published}"
    password = secrets.token_urlsafe(24)
    with compose_stack(services, variables={"FRAUD_POSTGRES_PASSWORD": password}) as ports:
        db = URL.create(
            "postgresql+asyncpg",
            username="fraud",
            password=password,
            host="127.0.0.1",
            port=ports["postgres"],
            database="fraud",
        )
        cfg = Config(str(ROOT / "backend/alembic.ini"))
        cfg.attributes["database_url"] = db
        command.upgrade(cfg, "head")
        yield (
            create_app(
                Settings(
                    database_url=db.render_as_string(hide_password=False),
                    redis_url=f"redis://127.0.0.1:{ports['redis']}/0",
                )
            ),
            f"127.0.0.1:{published}",
        )


@pytest.mark.asyncio
async def test_live_replay(streaming, tmp_path):
    app, broker = streaming
    async with (
        asyncio.timeout(180),
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
        AIOKafkaProducer(bootstrap_servers=broker, acks="all") as producer,
    ):
        assert (await client.get("/readyz")).status_code == 200
        db = app.state.db
        n = 40
        for i in range(n):
            amount = 10 + 5 * i
            body = {
                "external_tx_id": f"tx-{i}",
                "amount": amount,
                "card_uid": f"card-{i % 4}",
                "device_id": f"device-{i % 2}",
                "tx_timestamp": f"2026-12-01T11:00:{i:02d}Z",
                "features": {
                    "TransactionAmt": amount,
                    "ProductCD": "W",
                    "card1": 2001 + i % 4,
                    "addr1": None if i % 4 == 0 else 110,
                    "P_emaildomain": "gmail.com",
                },
            }
            response = await client.post("/v1/scoring", json=body, headers={"Idempotency-Key": f"key-{i}"})
            assert response.status_code == 200

        async def counts():
            async with db.session() as session:
                return (
                    await session.execute(
                        text(
                            "SELECT count(*), count(*) FILTER (WHERE projected), count(*) FILTER (WHERE published), "
                            "(SELECT count(*) FROM consumed_scoring_events) FROM scoring_outbox"
                        )
                    )
                ).one()

        await app.state.shadow.queue.join()
        await app.state.projection_batcher.flush()
        assert await counts() == (n, n, 0, 0)

        async def lose_ack(topic, **kwargs):
            await producer.send_and_wait(topic, **kwargs)
            raise TimeoutError("injected loss after produce")

        with pytest.raises(TimeoutError, match="injected"):
            await relay_batch(db, AsyncMock(send_and_wait=lose_ack), 1)
        assert await counts() == (n, n, 0, 0)
        assert await relay_batch(db, producer) == n
        assert await counts() == (n, n, n, 0)

        async def replay(group):
            async with subscriber(broker, group) as consumer:
                seen = []

                async def receive():
                    record = await consumer.getone()
                    assert record.key.startswith(b"card-")
                    seen.append(json.loads(record.value)["event_id"])
                    return record

                async def commit(offsets):
                    async with db.session() as session:
                        assert await session.scalar(
                            text("SELECT EXISTS(SELECT 1 FROM consumed_scoring_events WHERE event_id=:id)"),
                            {"id": seen[-1]},
                        )
                    await consumer.commit(offsets)

                reader = AsyncMock(getone=receive, commit=commit)
                for _ in range(n + 1):
                    await consume_one(db, reader)
                assert len(set(seen)) == n
                assert sum([await consumer.committed(tp) for tp in consumer.assignment()]) == n + 1

        async with asyncio.TaskGroup() as group:
            for name in ("sink-a", "sink-b"):
                group.create_task(replay(name))
        assert await counts() == (n, n, n, n)
        print("40 scores, 41 broker records x 2 groups, 40 sink rows, 0 duplicates")
        from ml.src.drift_monitor import run

        path = tmp_path / "drift-report.md"
        result = await run(
            db,
            path,
            "Synthetic live replay drill (4 cards, 2 devices, repeated observations). Descriptive only, not production evidence",
        )
        assert result["current_rows"] == n and result["policy_version"] == "1.1"
        assert result["non_gating_while_hold"] == (result["promotion_status"] == "HOLD_MODEL_PROMOTION")
        report = path.read_text(encoding="utf-8")
        assert result["promotion_status"] in report and "log1p" in report
        if os.getenv("WRITE_DRILL_REPORT") == "1":
            (ROOT / "docs/04-ml-reports/live-drift-report.md").write_text(report, encoding="utf-8", newline="\n")
