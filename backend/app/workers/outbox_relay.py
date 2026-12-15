"""Publish committed scores, retaining the row lock until the broker acknowledges."""

import asyncio
import json
import os

from aiokafka import AIOKafkaProducer  # type: ignore[import-untyped]
from sqlalchemy import select

from backend.app.db.models import ScoringOutbox, Transaction
from backend.app.workers import TOPIC, database


async def relay_batch(db, producer, limit: int = 50) -> int:
    if not 1 <= limit <= 500:
        raise ValueError("Batch size must be between 1 and 500")
    stmt = (
        select(ScoringOutbox, Transaction.card_uid)
        .join(Transaction)
        .where(~ScoringOutbox.published)
        .order_by(ScoringOutbox.created_at, ScoringOutbox.transaction_id)
        .limit(limit)
        .with_for_update(of=ScoringOutbox, skip_locked=True)
    )
    async with db.transaction() as session:
        rows = (await session.execute(stmt)).all()
        for row, card_uid in rows:
            event = {**row.payload, "event_id": str(row.transaction_id)}
            async with asyncio.timeout(30):
                await producer.send_and_wait(
                    TOPIC,
                    key=card_uid.encode("utf-8"),
                    value=json.dumps(event, allow_nan=False, separators=(",", ":")).encode("utf-8"),
                )
            row.published = True
        return len(rows)


async def main() -> None:
    db = database()
    try:
        async with AIOKafkaProducer(bootstrap_servers=os.environ["FRAUD_KAFKA_BOOTSTRAP"], acks="all") as producer:
            while True:
                if not await relay_batch(db, producer):
                    await asyncio.sleep(0.5)
    finally:
        await db.dispose()


if __name__ == "__main__":
    asyncio.run(main())
