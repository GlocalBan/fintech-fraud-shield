import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert

from backend.app.db.models import ScoringOutbox, ShadowPrediction
from backend.app.services.model_service import policy_audit

logger = logging.getLogger("fraud.shadow")


class ShadowRunner:
    def __init__(self, async_session_factory, registry, counter, metrics=None):
        self.metrics = metrics
        self.sessions = async_session_factory
        self.registry = registry
        self.counter = counter
        # Absorb the bounded release burst without allowing unbounded background work.
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=512)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shadow")
        self.worker = asyncio.create_task(self.run())

    def failed(self):
        self.counter.inc()
        logger.warning("shadow_score_failed")

    def submit(self, tx_id, version, role, row, amount, rule, queue_lambda=0.0, guard=None, active=None):
        try:
            self.queue.put_nowait((tx_id, version, role, row, amount, rule, queue_lambda, guard, active))
        except asyncio.QueueFull:
            self.failed()

    async def run(self):
        while True:
            tx_id, version, role, row, amount, rule, queue_lambda, guard, active = await self.queue.get()
            try:
                async with asyncio.timeout(1):
                    score = await asyncio.get_running_loop().run_in_executor(
                        self.pool, self.registry.predict, role, row
                    )
                    audit = policy_audit(score, amount, rule, queue_lambda, guard, self.registry)
                    prediction = (
                        insert(ShadowPrediction)
                        .values(transaction_id=tx_id, model_version=version, calibrated_prob=score)
                        .cte("shadow")
                    )
                    async with self.sessions.begin() as session:
                        await session.execute(
                            update(ScoringOutbox)
                            .where(ScoringOutbox.transaction_id == tx_id)
                            .values(payload=ScoringOutbox.payload.concat({"_shadow": audit}))
                            .add_cte(prediction)
                        )
                    if active is not None and self.metrics is not None:
                        self.metrics.compare_shadow(active, audit["action"], score)
            except Exception:  # noqa: BLE001 - isolate inference and database failures from the queue
                self.failed()
            finally:
                self.queue.task_done()

    async def close(self):
        try:
            async with asyncio.timeout(8):
                await self.queue.join()
        except TimeoutError:
            while not self.queue.empty():
                self.queue.get_nowait()
                self.queue.task_done()
                self.failed()
        finally:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
            await asyncio.to_thread(self.pool.shutdown, cancel_futures=True)
