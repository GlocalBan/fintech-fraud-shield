"""Short PostgreSQL leases fence acknowledgements from stale relay processes."""

import asyncio
import json
import os
from datetime import timedelta
from uuid import uuid4

from aiokafka import AIOKafkaProducer  # type: ignore[import-untyped]
from sqlalchemy import func, or_, select, update

from backend.app.db.models import ScoringOutbox, Transaction
from backend.app.workers import TOPIC, database, run_worker


async def claim(db, limit: int, lease_ttl_seconds: int):
    if not 1 <= limit <= 500 or lease_ttl_seconds <= 0:
        raise ValueError("Expected batch size 1..500 and positive TTL")
    token = uuid4().hex
    stmt = (
        select(
            ScoringOutbox.transaction_id,
            Transaction.card_uid,
            ScoringOutbox.payload,
            ScoringOutbox.queue_lambda,
            ScoringOutbox.effective_review_ops_cost,
        )
        .join(Transaction, Transaction.id == ScoringOutbox.transaction_id)
        .where(
            ~ScoringOutbox.published, or_(ScoringOutbox.lease_until.is_(None), ScoringOutbox.lease_until <= func.now())
        )
        .order_by(ScoringOutbox.created_at, ScoringOutbox.transaction_id)
        .limit(limit)
        .with_for_update(of=ScoringOutbox, skip_locked=True)
    )
    async with db.transaction() as session:
        rows = (await session.execute(stmt)).all()
        if rows:
            await session.execute(
                update(ScoringOutbox)
                .where(ScoringOutbox.transaction_id.in_([row.transaction_id for row in rows]))
                .values(lease_token=token, lease_until=func.now() + timedelta(seconds=lease_ttl_seconds))
            )
    return token, rows


async def finish(db, token, acked_ids, failed_ids) -> int:
    release = update(ScoringOutbox).where(ScoringOutbox.lease_token == token).values(lease_token=None, lease_until=None)
    confirmed = 0
    async with db.transaction() as session:
        if acked_ids:
            result = await session.execute(
                release.where(ScoringOutbox.transaction_id.in_(acked_ids)).values(
                    published=True, published_at=func.now()
                )
            )
            confirmed = result.rowcount
        if failed_ids:
            await session.execute(release.where(ScoringOutbox.transaction_id.in_(failed_ids)))
    return confirmed


async def relay_batch(db, producer, limit: int = 50, lease_ttl_seconds: int = 60) -> int:
    token, rows = await claim(db, limit, lease_ttl_seconds)
    if not rows:
        return 0
    acked_ids = []
    try:
        async with asyncio.timeout(lease_ttl_seconds):
            for uid, card_uid, payload, queue_lambda, review_cost in rows:
                event = {k: v for k, v in payload.items() if k not in ("_policy", "_shadow")}
                event["event_id"] = str(uid)
                event["metadata"] = {"queue_lambda": queue_lambda, "effective_review_ops_cost": review_cost}
                await producer.send_and_wait(
                    TOPIC,
                    key=card_uid.encode("utf-8"),
                    value=json.dumps(event, allow_nan=False, separators=(",", ":")).encode("utf-8"),
                )
                acked_ids.append(uid)
    finally:
        # Sequential sends leave one unacknowledged suffix, including any unsent rows.
        failed_ids = [row.transaction_id for row in rows[len(acked_ids) :]]
        confirmed = await finish(db, token, acked_ids, failed_ids)
    return confirmed


async def main(once: bool) -> None:
    db = database()
    try:
        async with AIOKafkaProducer(bootstrap_servers=os.environ["FRAUD_KAFKA_BOOTSTRAP"], acks="all") as producer:
            while True:
                count = await relay_batch(db, producer)
                if once:
                    return
                if not count:
                    await asyncio.sleep(0.5)
    finally:
        await db.dispose()


if __name__ == "__main__":
    run_worker(main)
