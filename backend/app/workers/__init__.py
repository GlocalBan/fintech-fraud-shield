"""Run stream workers independently of the HTTP server."""

import os

from backend.app.db.session import Database

TOPIC = "transactions.scored"


def database() -> Database:
    return Database(os.environ["FRAUD_DATABASE_URL"])
