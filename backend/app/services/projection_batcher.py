"""Best-effort acknowledgements. PostgreSQL's unprojected rows remain the recovery queue."""

import asyncio
import logging
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger("fraud.projection")
# ORDER BY on the locking read forces deterministic tuple lock order even with a hash join.
MARK = text("""
WITH locked AS MATERIALIZED (
 SELECT o.transaction_id FROM scoring_outbox o
 JOIN unnest(CAST(:ids AS uuid[])) AS b(id) ON o.transaction_id=b.id
 WHERE NOT o.projected ORDER BY o.transaction_id FOR UPDATE OF o
)
UPDATE scoring_outbox AS o SET projected=TRUE FROM locked
WHERE o.transaction_id=locked.transaction_id AND NOT o.projected
""")
DEGRADED = text("""
WITH locked AS MATERIALIZED (
 SELECT transaction_id FROM scoring_outbox WHERE transaction_id=ANY(CAST(:ids AS uuid[]))
 ORDER BY transaction_id FOR UPDATE
)
UPDATE scoring_outbox AS o SET payload=jsonb_set(payload,'{_policy,degraded_mode}','true'::jsonb)
FROM locked WHERE o.transaction_id=locked.transaction_id
""")


# Persist the degraded audit and ACK together when recovery was the first
# successful Redis writer. Never clear an earlier failure (including on retry).
RECOVERED = text("""
WITH locked AS MATERIALIZED (
 SELECT transaction_id FROM scoring_outbox WHERE transaction_id=ANY(CAST(:ids AS uuid[]))
 ORDER BY transaction_id FOR UPDATE
)
UPDATE scoring_outbox AS o SET projected=TRUE,
 payload=jsonb_set(payload,'{_policy,degraded_mode}','true'::jsonb)
FROM locked WHERE o.transaction_id=locked.transaction_id
""")

PENDING_AGE = text("""SELECT GREATEST(0,EXTRACT(epoch FROM now()-min(created_at)))
 FROM scoring_outbox WHERE NOT projected""")
RETRYABLE = (SQLAlchemyError, OSError, TimeoutError)


class AsyncProjectionBatcher:
    def __init__(self, db, metrics, store=None):
        self.db = db
        self.store = store
        self.metrics = metrics
        self.queue: asyncio.Queue[tuple[UUID, bool, bool]] = asyncio.Queue(maxsize=4096)
        self.worker: asyncio.Task | None = None
        self.wake = asyncio.Event()
        self.lock = asyncio.Lock()
        self.stopping = False

    def enqueue_nowait(self, uid, *, failed=False, recovered=False):
        try:
            self.queue.put_nowait((uid, failed, recovered))
        except asyncio.QueueFull:
            self.metrics.dropped.inc()
            return
        self.metrics.depth.inc()
        if self.queue.qsize() >= 100 or failed:
            self.wake.set()

    def start(self):
        if self.worker is None:
            self.stopping = False
            self.worker = asyncio.create_task(self._run())

    async def _run(self):
        loop = asyncio.get_running_loop()
        next_sweep = loop.time() + 1
        while not self.stopping:
            try:
                async with asyncio.timeout(0.05):
                    await self.wake.wait()
            except TimeoutError:
                pass
            self.wake.clear()
            await self.flush()
            if self.store is not None and not self.stopping and loop.time() >= next_sweep:
                try:
                    await self.sweep_pending()
                except RETRYABLE as exc:
                    logger.error("projection_sweep_failed %s", type(exc).__name__)
                next_sweep = loop.time() + 1

    async def sweep_pending(self):
        from backend.app.services.scoring_service import project

        async with self.db.session() as session:
            age = float(await session.scalar(PENDING_AGE))
        self.metrics.pending_age.set(age)
        if age > 5:
            await project(
                self.db,
                self.store,
                text("scoring_outbox.created_at < now()-interval '5 seconds'"),
                self,
                {},
                sweep=True,
            )
            await self.flush()

    async def _write(self, statement, ids):
        async with self.db.transaction() as session:
            result = await session.execute(statement, {"ids": ids})
            return result.rowcount

    async def _commit(self, statement, ids):
        if not ids:
            return
        ordered = sorted(ids)
        for attempt, delay in enumerate((0.0, 0.025, 0.075)):
            if delay:
                await asyncio.sleep(delay)
            try:
                rows = await self._write(statement, ordered)
            except RETRYABLE as exc:
                if attempt == 2:
                    self.metrics.dropped.inc(len(ordered))
                    logger.error("projection_flush_failed %s", type(exc).__name__)
                continue
            if statement is not DEGRADED:
                self.metrics.flushes.inc()
                self.metrics.rows.inc(rows)
            return

    async def flush(self):
        async with self.lock:
            remaining = self.queue.qsize()
            while remaining:
                batch = [self.queue.get_nowait() for _ in range(min(remaining, 100))]
                remaining -= len(batch)
                self.metrics.depth.dec(len(batch))
                try:
                    failed = {uid for uid, error, _ in batch if error}
                    recovered = {uid for uid, _, repaired in batch if repaired}
                    normal = {uid for uid, _, _ in batch} - failed - recovered
                    await self._commit(MARK, normal)
                    await self._commit(DEGRADED, failed - recovered)
                    await self._commit(RECOVERED, recovered)
                finally:
                    for _ in batch:
                        self.queue.task_done()

    async def stop_and_flush(self):
        self.stopping = True
        self.wake.set()
        if self.worker is not None:
            await self.worker
            self.worker = None
        await self.flush()
