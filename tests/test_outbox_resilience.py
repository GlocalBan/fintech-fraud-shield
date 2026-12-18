"""Disk-backed outbox plan measurements and defensive projection recovery checks."""

import asyncio
import json
import secrets
from statistics import median

import asyncpg
import pytest
import test_scoring_acid_and_locks as scoring
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.engine import URL

from backend.app.db.models import ScoringOutbox
from backend.app.feature_store.redis_online_store import PREFIX
from backend.app.services.projection_batcher import MARK, PENDING_AGE
from shared.feature_spec import EDGE_CAP

BASE = "0009_outbox_isolated_columns"
HEAD = "0010_outbox_pending_age"
INDEX = "ix_scoring_pending_created_at"
EXPLAIN = "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + PENDING_AGE.text
TOTAL = 202_000


def test_pending_metadata():
    scripts = ScriptDirectory.from_config(Config(str(scoring.ROOT / "backend/alembic.ini")))
    assert scripts.get_current_head() == HEAD
    assert scripts.get_revision(HEAD).down_revision == BASE
    index = next(i for i in ScoringOutbox.__table__.indexes if i.name == INDEX)
    assert list(index.columns.keys()) == ["created_at"] and not index.unique
    assert str(index.dialect_options["postgresql"]["where"]) == "NOT projected"


@pytest.fixture
def plan_config(compose_service):
    password = secrets.token_urlsafe(24)
    service = {
        "image": "postgres:17-alpine",
        "mem_limit": "512m",
        "volumes": ["data:/var/lib/postgresql/data"],
        "environment": {"POSTGRES_PASSWORD": "${PLAN_PASSWORD:?}", "POSTGRES_USER": "fraud", "POSTGRES_DB": "fraud"},
        "healthcheck": {
            "test": ["CMD", "pg_isready", "-h", "127.0.0.1", "-U", "fraud", "-d", "fraud"],
            "interval": "1s",
            "timeout": "3s",
            "retries": 45,
        },
    }
    with compose_service("postgres", 5432, service, variables={"PLAN_PASSWORD": password}) as port:
        cfg = Config(str(scoring.ROOT / "backend/alembic.ini"))
        cfg.attributes["database_url"] = URL.create(
            "postgresql+asyncpg", username="fraud", password=password, host="127.0.0.1", port=port, database="fraud"
        )
        yield cfg


async def seed(conn):
    assert conn.get_server_version().major == 17
    # The coprime stride spreads pending work throughout the heap. Each
    # even-sized cohort contains equal numbers of published and unpublished rows.
    await conn.execute("""
        WITH tx AS (
            INSERT INTO transactions(id, external_tx_id, idempotency_key, card_uid, amount, tx_timestamp)
            SELECT gen_random_uuid(), i::text, 'seed-'||i, 'card-'||i, 120,
                   now() - interval '30 days' * (i / 201999.0)
            FROM generate_series(0, 201999) AS i
            RETURNING id, external_tx_id::int AS n, tx_timestamp
        )
        INSERT INTO scoring_outbox(transaction_id, request_hash, payload, created_at, projected, published)
        SELECT id, repeat('a',64), jsonb_build_object('decision','APPROVE','sequence',n),
               tx_timestamp, (n * 7919) % 202000 >= 2000, n % 2 = 0 FROM tx
    """)


async def snapshot(conn, revision):
    assert await conn.fetchval("SELECT version_num FROM alembic_version") == revision
    counts = await conn.fetchrow("""SELECT (SELECT count(*) FROM transactions), count(*),
        count(*) FILTER (WHERE NOT projected), count(*) FILTER (WHERE published)
        FROM scoring_outbox""")
    assert tuple(counts) == (TOTAL, TOTAL, 2000, TOTAL // 2)
    sample = await conn.fetch("""SELECT transaction_id,sha256(convert_to(payload::text,'UTF8'))
        FROM scoring_outbox WHERE (payload->>'sequence')::int % 1000 = 0 ORDER BY transaction_id""")
    assert len(sample) == 202
    indexes = await conn.fetch("SELECT indexname,indexdef FROM pg_indexes WHERE schemaname='public'")
    return sample, dict(indexes)


async def legacy_write(conn):
    # Exercise the previous writer in a rolled-back transaction to keep the cohort fixed.
    tx = conn.transaction()
    await tx.start()
    try:
        uid = await conn.fetchval("""INSERT INTO transactions(id,external_tx_id,idempotency_key,card_uid,amount,tx_timestamp)
            VALUES(gen_random_uuid(),'legacy','legacy','legacy',120,now()) RETURNING id""")
        await conn.execute(
            """INSERT INTO scoring_outbox(transaction_id,request_hash,payload,traceparent,chronon_snapshot)
            VALUES($1,repeat('b',64),'{"decision":"REVIEW"}','probe','{"v":3}')""",
            uid,
        )
        row = await conn.fetchrow(
            """SELECT payload->>'decision', traceparent, chronon_snapshot->>'v', projected, published
            FROM scoring_outbox WHERE transaction_id=$1""",
            uid,
        )
        assert tuple(row) == ("REVIEW", "probe", "3", False, False)
    finally:
        await tx.rollback()


def scan_node(plan):
    if plan.get("Relation Name") == "scoring_outbox":
        return plan
    for child in plan.get("Plans", []):
        node = scan_node(child)
        if node is not None:
            return node
    return None


async def measure(conn, pending, revision):
    assert await conn.fetchval("SELECT version_num FROM alembic_version") == revision
    valid = await conn.fetchrow(
        """SELECT indisvalid,indisready,pg_relation_size(indexrelid)
        FROM pg_index WHERE indexrelid=to_regclass($1)""",
        INDEX,
    )
    if revision == HEAD:
        assert valid and valid["indisvalid"] and valid["indisready"]
    else:
        assert valid is None
        if pending != 2000:
            await conn.execute(
                """UPDATE scoring_outbox SET projected = ((payload->>'sequence')::int * 7919) % 202000 >= $1
                WHERE projected <> (((payload->>'sequence')::int * 7919) % 202000 >= $1)""",
                pending,
            )
    await conn.execute("VACUUM ANALYZE scoring_outbox")
    async with conn.transaction():
        await conn.execute("SET TRANSACTION READ ONLY")
        assert await conn.fetchval("SHOW transaction_read_only") == "on"
        counts = await conn.fetchrow("""SELECT count(*),count(*) FILTER (WHERE NOT projected),
            count(*) FILTER (WHERE NOT projected AND published),count(*) FILTER (WHERE published) FROM scoring_outbox""")
        assert tuple(counts) == (TOTAL, pending, pending // 2, TOTAL // 2)
        age = await conn.fetchval(PENDING_AGE.text)
        assert (age > 0) if pending else (age == 0)
        runs = [json.loads(await conn.fetchval(EXPLAIN))[0] for _ in range(13)][3:]
    roots = [r["Plan"] for r in runs]
    scans = [scan_node(root) for root in roots]
    if revision == HEAD and pending == 2000:
        assert all(s["Node Type"] in ("Index Scan", "Index Only Scan") and s.get("Index Name") == INDEX for s in scans)
    times = sorted(r["Execution Time"] for r in runs)
    # Root counters include children. Never add subplan buffers a second time.
    buffers = median(r["Shared Hit Blocks"] + r["Shared Read Blocks"] for r in roots)
    print(
        "H16",
        revision,
        pending,
        json.dumps(
            {
                "nodes": sorted({s["Node Type"] for s in scans}),
                "indexes": sorted(
                    {node["Index Name"] for s in scans for node in (s, *s.get("Plans", [])) if "Index Name" in node}
                ),
                "median_ms": median(times),
                "p95_nearest_rank_ms": times[-1],
                "buffers": buffers,
                "heap_fetches": median(s["Heap Fetches"] for s in scans)
                if all("Heap Fetches" in s for s in scans)
                else None,
                "index_bytes": valid[2] if valid else None,
                "valid_ready": list(valid[:2]) if valid else None,
            }
        ),
    )
    return buffers


@pytest.mark.postgres
def test_pending_age_roundtrip(plan_config):
    cfg = plan_config
    url = cfg.attributes["database_url"].set(drivername="postgresql").render_as_string(hide_password=False)

    async def run(operation, *args):
        conn = await asyncpg.connect(url, timeout=15, command_timeout=180)
        try:
            return await operation(conn, *args)
        finally:
            await conn.close(timeout=10)

    command.upgrade(cfg, BASE)
    asyncio.run(run(seed))
    sample, original = asyncio.run(run(snapshot, BASE))
    assert INDEX not in original
    for pending in (2000, 0, 100, 10000):
        if pending != 2000:
            command.downgrade(cfg, BASE)
        before = asyncio.run(run(measure, pending, BASE))
        command.upgrade(cfg, HEAD)
        after = asyncio.run(run(measure, pending, HEAD))
        if pending == 2000:
            assert before > 0 and after <= 0.20 * before
            command.check(cfg)
            updated, expanded = asyncio.run(run(snapshot, HEAD))
            assert sample == updated and set(expanded) == set(original) | {INDEX}
            assert original.items() <= expanded.items()
            asyncio.run(run(legacy_write))
            command.downgrade(cfg, BASE)
            assert asyncio.run(run(snapshot, BASE)) == (sample, original)
            asyncio.run(run(legacy_write))
            command.upgrade(cfg, HEAD)
            assert asyncio.run(run(snapshot, HEAD)) == (sample, expanded)
            command.check(cfg)
            print("H16 roundtrip 0009 -> 0010 -> 0009 -> 0010, 202 hashes and legacy reads/writes verified")


live = scoring.live


async def vector(state, response):
    async with state.db.session() as session:
        return await session.scalar(
            text("SELECT feature_vector FROM fraud_predictions WHERE transaction_id=:uid"),
            {"uid": response.json()["transaction_id"]},
        )


async def effects(state, card, key):
    """Compare the full history, exact receipt and controller state across replay."""

    async def read():
        redis = state.redis
        receipt = PREFIX + "seen:" + key
        assert await redis.exists(receipt) == 1
        rows = await redis.zrange(PREFIX + "card:" + card, 0, -1, withscores=True)
        assert sum(member.split(b"|", 1)[0] == key.encode("utf-8") for member, _ in rows) == 1
        return rows, await redis.get(receipt), await redis.hgetall(PREFIX + "review_queue")

    return await state.store.io.run(read())


async def pending(state, expected):
    async with state.db.session() as session:
        total, outstanding = (
            await session.execute(text("SELECT count(*), count(*) FILTER (WHERE NOT projected) FROM scoring_outbox"))
        ).one()
    assert total == expected
    return outstanding


async def seed_projections(state, count, *, offset=0, device=None):
    """Commit distinct durable rows, project through Lua, then queue one ACK per event."""
    async with state.db.transaction() as session:
        rows = (
            await session.execute(
                text("""
            WITH tx AS (
                INSERT INTO transactions(id,external_tx_id,idempotency_key,card_uid,device_id,amount,tx_timestamp)
                SELECT gen_random_uuid(),'seed-'||i,'seed-'||i,'seed-'||i,:device,10,to_timestamp(1796122740)
                FROM generate_series(CAST(:first AS int), CAST(:last AS int)) AS i
                RETURNING id, external_tx_id
            ), events AS (
                INSERT INTO scoring_outbox(transaction_id,request_hash,payload,created_at)
                SELECT id,repeat('b',64),'{"decision":"APPROVE"}',now()-interval '10 seconds' FROM tx
                RETURNING transaction_id
            )
            SELECT id,external_tx_id FROM tx JOIN events ON transaction_id=id
        """),
                {"device": device, "first": offset + 1, "last": offset + count},
            )
        ).all()
    assert len(rows) == count

    async def project_rows():
        for _, key in rows:
            await state.store.lookup(
                card_uid=key, external_tx_id=key, tx_ts=1796122740, amount=10, device_id=device, decision="APPROVE"
            )

    await state.store.io.run(project_rows())
    for uid, _ in rows:
        state.projection_batcher.enqueue_nowait(uid)


@pytest.fixture(scope="module")
def stack(compose_stack):
    def named(services, **kwargs):
        services["postgres"][1]["volumes"] = ["data:/var/lib/postgresql/data"]
        return compose_stack(services, **kwargs)

    with scoring.scoring_stack(named) as settings:
        yield settings


@pytest.mark.asyncio
async def test_h18_late_arrival_and_retries(live):
    client, state = live

    async def submit(key, timestamp="11:00:00", amount=120):
        body = scoring.body(key, amount)
        body.update(card_uid="boundary", tx_timestamp=f"2026-12-01T{timestamp}Z")
        return await client.post("/v1/scoring", json=body, headers={"Idempotency-Key": "idem-" + key})

    for key, timestamp, amount in (
        ("outside", "09:59:59", 1),
        ("lower", "10:00:00", 2),
        ("inside", "10:00:01", 4),
        ("peer", "11:00:00", 8),
        ("future", "11:00:01", 16),
        ("late", "10:30:00", 32),
    ):
        assert (await submit(key, timestamp, amount)).status_code == 200
    first = await submit("target")
    assert first.status_code == 200
    assert (await vector(state, first))[5:9] == [3, 4, 38, 39]
    before = await effects(state, "boundary", "target")
    replies = await asyncio.gather(*(submit("target") for _ in range(20)))
    assert all(r.status_code == 200 and r.content == first.content for r in replies)
    assert (await submit("target", amount=121)).status_code == 409
    await state.projection_batcher.flush()
    async with state.db.session() as session:
        assert (
            await session.scalar(
                text("""SELECT count(*) FROM transactions
            WHERE external_tx_id='target' OR idempotency_key='idem-target'""")
            )
            == 1
        )
    assert await pending(state, 7) == 0
    assert await effects(state, "boundary", "target") == before
    assert len(before[0]) == 7


@pytest.mark.asyncio
async def test_h19_saturated_history(live):
    client, state = live
    assert EDGE_CAP == 500
    batch = state.projection_batcher
    await batch.stop_and_flush()
    await seed_projections(state, 499, device="shared")
    await batch.flush()
    for n in (499, 500, 501):
        assert await state.store.io.run(state.redis.zcard(PREFIX + "device:shared")) == min(n, EDGE_CAP)
        key = f"probe-{n}"
        body = scoring.body(key)
        body.update(device_id="shared", tx_timestamp=f"2026-12-01T11:00:0{n - 499}Z")
        reply = await client.post("/v1/scoring", json=body, headers={"Idempotency-Key": key})
        assert reply.status_code == 200 and reply.headers["X-Fraud-Degraded-Mode"] == "false"
        features = await vector(state, reply)
        assert features[9:12] == [n, n, n] and features[14] == n
        await batch.flush()
        assert await pending(state, n + 1) == 0
    assert await state.store.io.run(state.redis.zcard(PREFIX + "device:shared")) == EDGE_CAP


@pytest.mark.asyncio
async def test_h19_ack_overflow(live):
    _, state = live
    batch = state.projection_batcher
    await batch.stop_and_flush()
    assert batch.queue.maxsize == 4096
    await seed_projections(state, 4096)
    assert batch.queue.full() and batch.metrics.dropped._value.get() == 0
    await seed_projections(state, 1, offset=4096)
    assert batch.queue.qsize() == 4096 and batch.metrics.dropped._value.get() == 1
    assert await pending(state, 4097) == 4097
    await batch.flush()
    await batch.queue.join()
    assert await pending(state, 4097) == 1
    before = await effects(state, "seed-4097", "seed-4097")
    await batch.sweep_pending()
    assert await pending(state, 4097) == 0
    assert await effects(state, "seed-4097", "seed-4097") == before
    assert batch.metrics.rows._value.get() == 4097 and batch.metrics.dropped._value.get() == 1


@pytest.mark.asyncio
async def test_h20_ack_interruption(live, monkeypatch):
    client, state = live
    batch = state.projection_batcher
    await batch.stop_and_flush()
    response = await scoring.post(client, "interrupted")
    assert response.status_code == 200 and response.headers["X-Fraud-Degraded-Mode"] == "false"
    await state.shadow.queue.join()
    before = await effects(state, "card_interrupted", "interrupted")
    assert len(before[0]) == 1
    attempts = 0

    async def unavailable(statement, ids):
        nonlocal attempts
        assert statement is MARK and len(ids) == 1
        attempts += 1
        raise OSError("Temporary ACK connection loss")

    with monkeypatch.context() as patch:
        patch.setattr(batch, "_write", unavailable)
        await batch.flush()
    assert attempts == 3 and batch.metrics.dropped._value.get() == 1
    assert await pending(state, 1) == 1
    async with state.db.transaction() as session:
        await session.execute(text("UPDATE scoring_outbox SET created_at=now()-interval '10 seconds'"))
    committed = asyncio.Event()
    original = batch._write

    async def observe(statement, ids):
        rows = await original(statement, ids)
        if statement is MARK and rows == 1:
            committed.set()
        return rows

    monkeypatch.setattr(batch, "_write", observe)
    batch.start()
    async with asyncio.timeout(10):
        await committed.wait()
        await batch.queue.join()
    assert await pending(state, 1) == 0
    assert await effects(state, "card_interrupted", "interrupted") == before
    retry = await scoring.post(client, "interrupted")
    assert retry.status_code == 200 and retry.content == response.content
    assert await effects(state, "card_interrupted", "interrupted") == before
