import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from backend.app.db.models import ShadowPrediction

logger = logging.getLogger("fraud.shadow")


class ShadowRunner:
    def __init__(self, async_session_factory, registry, counter):
        self.sessions = async_session_factory
        self.registry = registry
        self.counter = counter
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=64)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shadow")
        self.worker = asyncio.create_task(self.run())

    def failed(self):
        self.counter.inc()
        logger.warning("shadow_score_failed")

    def submit(self, tx_id, version, role, row):
        try:
            self.queue.put_nowait((tx_id, version, role, row))
        except asyncio.QueueFull:
            self.failed()

    async def run(self):
        while True:
            tx_id, version, role, row = await self.queue.get()
            try:
                async with asyncio.timeout(1):
                    score = await asyncio.get_running_loop().run_in_executor(
                        self.pool, self.registry.predict, role, row
                    )
                    async with self.sessions.begin() as session:
                        session.add(
                            ShadowPrediction(transaction_id=tx_id, model_version=version, calibrated_prob=score)
                        )
            except Exception:  # noqa: BLE001 - isolate inference and database failures from the queue
                self.failed()
            finally:
                self.queue.task_done()

    async def close(self):
        try:
            async with asyncio.timeout(2):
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
