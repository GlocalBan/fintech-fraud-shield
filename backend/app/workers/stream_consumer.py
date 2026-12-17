"""One serial offset frontier per consumer. Scale with consumer group members."""

import asyncio
import json
import os
from typing import Literal
from uuid import UUID

from aiokafka import AIOKafkaConsumer, TopicPartition  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.dialects.postgresql import insert

from backend.app.core.trace_context import extract
from backend.app.db.models import ConsumedScoringEvent
from backend.app.workers import TOPIC, database, run_worker
from shared.feature_spec import SCHEMA_HASH


class QueueMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    queue_lambda: float = Field(strict=True, ge=0)
    effective_review_ops_cost: float = Field(strict=True, ge=4)


class ScoredEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    metadata: QueueMetadata | None = None
    event_id: UUID
    transaction_id: UUID
    model_version: str = Field(min_length=1, max_length=128)
    schema_hash: str
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]
    calibrated_prob: float = Field(strict=True, ge=0, le=1)
    latency_ms: float = Field(strict=True, gt=0)


async def persist(db, payload) -> None:
    event = ScoredEvent.model_validate(payload)
    if event.schema_hash != SCHEMA_HASH or event.event_id != event.transaction_id:
        raise ValueError("Invalid scored event identity or schema")
    async with db.transaction() as session:
        await session.execute(
            insert(ConsumedScoringEvent)
            .values(
                event_id=event.event_id,
                transaction_id=event.transaction_id,
                payload=event.model_dump(mode="json", exclude_none=True),
            )
            # Either unique index can win a concurrent speculative insertion.
            .on_conflict_do_nothing()
        )


async def consume_one(db, consumer) -> None:
    record = await consumer.getone()
    await persist(db, json.loads(record.value))
    await consumer.commit({TopicPartition(record.topic, record.partition): record.offset + 1})
    trace = extract(getattr(record, "headers", None) or (), "traceparent")
    if trace:
        print(json.dumps({"event": "scored.committed", "trace_id": trace[3:35], "traceparent": trace}), flush=True)


def subscriber(bootstrap: str, group: str = "scored-sink-v1"):
    return AIOKafkaConsumer(
        TOPIC, bootstrap_servers=bootstrap, group_id=group, enable_auto_commit=False, auto_offset_reset="earliest"
    )


async def main(once: bool) -> None:
    db = database()
    try:
        async with subscriber(os.environ["FRAUD_KAFKA_BOOTSTRAP"]) as consumer:
            if once:
                async with asyncio.timeout(30):
                    await consume_one(db, consumer)
                return
            while True:
                await consume_one(db, consumer)
    finally:
        await db.dispose()


if __name__ == "__main__":
    run_worker(main)
