"""Process-local immutable scoring configuration, validated against the token in the velocity read."""

import asyncio
import hashlib
import json
from dataclasses import dataclass

from fastapi import HTTPException
from sqlalchemy import Table, func, select

from backend.app.db.models import ModelVersion, RiskRule
from backend.app.services.model_service import _LIVE, _XMIN, ActiveSnapshot, ScoringModel, artifact

TTL = 5.0


@dataclass(frozen=True)
class Configuration:
    epoch: int
    token: str
    expires: float
    models: ActiveSnapshot
    rules: tuple


def digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def statement():
    from typing import cast

    rules = select(func.jsonb_agg(cast(Table, RiskRule.__table__).table_valued())).where(RiskRule.enabled)
    return select(ModelVersion, _XMIN, rules.scalar_subquery()).where(_LIVE)


CONFIG_QUERY = statement()


class ConfigCache:
    def __init__(self, db, registry, store):
        self.db, self.registry, self.store = db, registry, store
        self.current: Configuration | None = None
        self.lock = asyncio.Lock()

    async def read(self):
        start = asyncio.get_running_loop().time()
        async with self.db.session() as session:
            rows = (await session.execute(CONFIG_QUERY)).all()
        models = {m.state: ScoringModel(m.model_version, m.schema_hash, m.artifact_uri) for m, _, _ in rows}
        if "CHAMPION" not in models:
            raise HTTPException(503)
        revision = tuple(sorted((m.state, m.model_version, xmin) for m, xmin, _ in rows))
        rules = tuple(sorted(({**r, "all": r["predicates"]} for r in rows[0][2] or []), key=lambda r: r["rule_id"]))
        current = models["CHAMPION"]
        if "CHALLENGER" in models:
            artifact(models["CHALLENGER"], self.registry)
        snapshot = ActiveSnapshot(revision, current, artifact(current, self.registry), models.get("CHALLENGER"))
        return Configuration(
            next(m.config_epoch for m, _, _ in rows if m.state == "CHAMPION"),
            f"{digest(revision)}:{digest(rules)}",
            start + TTL,
            snapshot,
            rules,
        )

    async def changed(self):
        # Commit succeeded. CAS fences reordered publishers across workers.
        async with self.lock:
            self.current = self.registry.active_snapshot = None
            fresh = await self.read()
            await self.store.publish(fresh.token, fresh.epoch)
            self.current = fresh

    async def resolve(self, token, redis_epoch, db_epoch):
        def hit():
            value = self.current
            return (
                value
                if (
                    value
                    and value.epoch == db_epoch == redis_epoch
                    and value.token == token
                    and asyncio.get_running_loop().time() < value.expires
                )
                else None
            )

        config = hit()
        if config is None:
            prior = self.current
            async with self.lock:
                config = hit()
                if (
                    config is None
                    and not token
                    and self.current is not prior
                    and self.current is not None
                    and self.current.epoch == db_epoch
                ):
                    config = self.current
                if config is None:
                    config = await self.read()
                    if token is not None and (token != config.token or redis_epoch != config.epoch):
                        await self.store.publish(config.token, config.epoch)
                    self.current = config
        self.registry.active_snapshot = config.models
        return config
