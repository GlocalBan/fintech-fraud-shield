"""Short PostgreSQL leases fence acknowledgements from stale relay processes."""

import asyncio
import json
import os
from datetime import timedelta
from time import monotonic
from uuid import uuid4

from aiokafka import AIOKafkaProducer  # type: ignore[import-untyped]
from sqlalchemy import func, or_, select, update

from backend.app.core.trace_context import valid
from backend.app.db.models import ScoringOutbox, Transaction
from backend.app.workers import TOPIC, database, run_worker


class DrainLimit:
    """Per-relay monotonic pacing. Do not accumulate credit while brokers are down."""

    def __init__(self, rate, *, clock=monotonic, sleep=asyncio.sleep):
        if rate <= 0:
            raise ValueError("Expected positive drain rate")
        self.clock = clock
        self.sleep = sleep
        self.interval = 1 / rate
        self.next = 0.0

    async def acquire(self):
        delay = self.next - self.clock()
        if delay > 0:
            await self.sleep(delay)
        self.next = self.clock() + self.interval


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
        # Acked and failed suffixes take row locks in the same order as the UNNEST batch.
        await session.execute(
            select(ScoringOutbox.transaction_id)
            .where(ScoringOutbox.lease_token == token)
            .order_by(ScoringOutbox.transaction_id)
            .with_for_update()
        )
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


def _public_payload(value):
    """Strip private fields before serialization, including nested JSON extensions."""
    if isinstance(value, dict):
        return {k: _public_payload(v) for k, v in value.items() if not k.startswith("_")}
    if isinstance(value, list):
        return [_public_payload(item) for item in value]
    return value


async def relay_batch(db, producer, limit: int = 50, lease_ttl_seconds: int = 60, *, limiter=None) -> int:
    token, rows = await claim(db, limit, lease_ttl_seconds)
    if not rows:
        return 0
    acked_ids = []
    try:
        async with asyncio.timeout(lease_ttl_seconds):
            for uid, card_uid, payload, queue_lambda, review_cost in rows:
                event = _public_payload(payload)
                event["event_id"] = str(uid)
                event["metadata"] = {"queue_lambda": queue_lambda, "effective_review_ops_cost": review_cost}
                if limiter is not None:
                    await limiter.acquire()
                trace = payload.get("_traceparent")
                options = {"headers": [("traceparent", trace.encode("ascii"))]} if valid(trace) else {}
                await producer.send_and_wait(
                    TOPIC,
                    key=card_uid.encode("utf-8"),
                    **options,
                    value=json.dumps(event, allow_nan=False, separators=(",", ":")).encode("utf-8"),
                )
                acked_ids.append(uid)
    finally:
        # Sequential sends leave one unacknowledged suffix, including any unsent rows.
        failed_ids = [row.transaction_id for row in rows[len(acked_ids) :]]
        confirmed = await finish(db, token, acked_ids, failed_ids)
    return confirmed


async def main(once: bool) -> None:
    rate = int(os.getenv("OUTBOX_RELAY_MAX_EVENTS_PER_SEC", "500"))
    limiter = DrainLimit(rate)
    db = database()
    try:
        async with AIOKafkaProducer(bootstrap_servers=os.environ["FRAUD_KAFKA_BOOTSTRAP"], acks="all") as producer:
            while True:
                count = await relay_batch(db, producer, limit=min(50, rate), limiter=limiter)
                if once:
                    return
                if not count:
                    await asyncio.sleep(0.5)
    finally:
        await db.dispose()


if __name__ == "__main__":
    run_worker(main)
