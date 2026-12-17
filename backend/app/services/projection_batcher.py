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


class AsyncProjectionBatcher:
    def __init__(self, db, metrics):
        self.db = db
        self.metrics = metrics
        self.queue: asyncio.Queue[tuple[UUID, bool]] = asyncio.Queue(maxsize=4096)
        self.worker: asyncio.Task | None = None
        self.wake = asyncio.Event()
        self.lock = asyncio.Lock()
        self.stopping = False

    def enqueue_nowait(self, uid, *, failed=False):
        try:
            self.queue.put_nowait((uid, failed))
        except asyncio.QueueFull:
            self.metrics.dropped.inc()
            return
        self.metrics.depth.inc()
        if self.queue.qsize() >= 100:
            self.wake.set()

    def start(self):
        if self.worker is None:
            self.stopping = False
            self.worker = asyncio.create_task(self._run())

    async def _run(self):
        while not self.stopping:
            try:
                async with asyncio.timeout(0.05):
                    await self.wake.wait()
            except TimeoutError:
                pass
            self.wake.clear()
            await self.flush()

    async def flush(self):
        async with self.lock:
            # Snapshot the frontier so a sustained producer cannot starve shutdown.
            remaining = self.queue.qsize()
            while remaining:
                batch = [self.queue.get_nowait() for _ in range(min(remaining, 100))]
                remaining -= len(batch)
                self.metrics.depth.dec(len(batch))
                try:
                    batch_ids = [uid for uid, failed in batch if not failed]
                    ids = sorted(set(batch_ids))
                    failed_ids = sorted({uid for uid, failed in batch if failed})
                    rows = 0
                    if ids:
                        async with self.db.transaction() as session:
                            result = await session.execute(MARK, {"ids": ids})
                            rows = result.rowcount
                        self.metrics.flushes.inc()
                        self.metrics.rows.inc(rows)
                    if failed_ids:
                        # Start a fresh lock sequence after the normal batch has committed.
                        async with self.db.transaction() as session:
                            await session.execute(DEGRADED, {"ids": failed_ids})
                except (SQLAlchemyError, OSError, TimeoutError) as exc:
                    self.metrics.dropped.inc(len(batch))
                    logger.error("projection_flush_failed %s", type(exc).__name__)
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
