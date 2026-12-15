"""Run stream workers independently of the HTTP server."""

import argparse
import asyncio
import os
import signal

from backend.app.db.session import Database

TOPIC = "transactions.scored"


def database() -> Database:
    return Database(os.environ["FRAUD_DATABASE_URL"])


def run_worker(main):
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Process one batch or one record and exit")
    args = parser.parse_args()

    async def run():
        task = asyncio.create_task(main(args.once))
        if os.name == "posix":
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
        try:
            await task
        except asyncio.CancelledError:
            return

    asyncio.run(run())
