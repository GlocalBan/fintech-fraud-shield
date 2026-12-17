import secrets
from datetime import UTC
from time import perf_counter
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert

from backend.app.db.models import ModelVersion, RiskRule
from backend.app.services import case_service, model_service, scoring_service

router = APIRouter(prefix="/v1")
Opaque = Annotated[str, Field(pattern=r"^[A-Za-z0-9._-]{1,128}$")]
Money = Annotated[float, Field(strict=True, ge=0, le=1000000, allow_inf_nan=False)]
Positive = Annotated[StrictInt, Field(ge=1)]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Features(Payload):
    TransactionAmt: Money
    ProductCD: Literal["C", "H", "R", "S", "W"]
    card1: StrictInt = Field(ge=0)
    addr1: StrictInt | None = Field(default=None, ge=0)
    P_emaildomain: str | None = Field(default=None, min_length=1, max_length=253)


class ScoreRequest(Payload):
    external_tx_id: Opaque
    amount: Money
    tx_timestamp: AwareDatetime
    card_uid: Opaque
    device_id: Opaque | None = None
    features: Features

    @field_validator("tx_timestamp", mode="before")
    @classmethod
    def timestamp_text(cls, value):
        if not isinstance(value, str) or "T" not in value.upper():
            raise ValueError("Expected a date-time")
        return value

    @model_validator(mode="after")
    def check_payload(self):
        if round(self.amount, 2) != self.amount or self.amount != self.features.TransactionAmt:
            raise ValueError("Expected matching USD cents")
        self.tx_timestamp = self.tx_timestamp.astimezone(UTC)
        if not 0 <= self.tx_timestamp.timestamp() <= 9_007_199_254:
            raise ValueError("Unsupported event time")
        return self


class Change(Payload):
    event: Literal["claim", "release", "resolve"]
    expected_version: Positive


class Predicate(Payload):
    field: Literal[
        "amount",
        "card_tx_count_1h",
        "card_tx_count_24h",
        "card_amount_sum_1h",
        "card_amount_sum_24h",
        "device_tx_count_1h",
        "device_tx_count_24h",
        "device_distinct_cards_24h",
    ]
    op: Literal["lt", "lte", "eq", "gte", "gt"]
    value: float = Field(strict=True, allow_inf_nan=False, ge=0)


class Rule(Payload):
    rule_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    priority: StrictInt = Field(ge=0, le=2147483647)
    enabled: StrictBool
    all: list[Predicate] = Field(min_length=1, max_length=16)
    action: Literal["APPROVE", "REVIEW", "BLOCK"]


def ready(request):
    state = request.app.state
    if state.error:
        raise HTTPException(503, state.error)
    return state


def bounded(request, name, default, maximum):
    values = request.query_params.getlist(name)
    if not values:
        return default
    value = values[0]
    if (
        len(values) != 1
        or not value.isascii()
        or not value.isdecimal()
        or len(value) > 6
        or not 1 <= int(value) <= maximum
    ):
        raise HTTPException(400)
    return int(value)


@router.post("/scoring")
async def scoring(body: ScoreRequest, request: Request, response: Response):
    # PostgreSQL JSONB reorders object keys. Emit identical bytes on first delivery and replay.
    started = perf_counter()
    state = ready(request)
    result, degraded, audit = await scoring_service.score(
        state, body, request.state.idempotency_key, request.state.traceparent
    )
    state.scoring_metrics.record(result, degraded, audit, perf_counter() - started, state.store.breaker.state)
    response.headers["X-Fraud-Degraded-Mode"] = str(degraded).lower()
    if "venn_abers_width" in audit:
        for name, key in (("Uncertainty-Width", "width"), ("Venn-Abers-P0", "p0"), ("Venn-Abers-P1", "p1")):
            response.headers["X-Fraud-" + name] = str(audit["venn_abers_" + key])
    return dict(sorted(result.items()))


@router.get("/cases")
async def cases(request: Request):
    page = bounded(request, "page", 1, 100000)
    limit = bounded(request, "limit", 20, 100)
    async with ready(request).db.session() as session:
        return await case_service.page_cases(session, page, limit)


@router.patch("/cases/{case_id}")
async def change_case(case_id: Opaque, body: Change, request: Request):
    async with ready(request).db.transaction() as session:
        return await case_service.resolve(session, case_id, body.event, body.expected_version)


def _require_admin_token(request: Request) -> None:
    token = request.app.state.settings.admin_token
    if request.app.state.settings.require_admin_token or token is not None:
        values = request.headers.getlist("X-Admin-Token")
        if not values:
            raise HTTPException(401)
        if (
            token is None
            or len(values) != 1
            or not values[0]
            or not secrets.compare_digest(values[0].encode("utf-8"), token.get_secret_value().encode("utf-8"))
        ):
            raise HTTPException(403)


@router.get("/rules")
async def rules(request: Request):
    _require_admin_token(request)
    async with ready(request).db.session() as session:
        rows = await session.scalars(select(RiskRule).order_by(RiskRule.priority, RiskRule.rule_id.collate("C")))
        return [scoring_service.rule_dict(r) for r in rows]


BUMP_EPOCH = text("UPDATE model_versions SET config_epoch=nextval('fraud_config_epoch_seq') WHERE state='CHAMPION'")


@router.put("/rules/{rule_id}")
async def put_rule(rule_id: Opaque, body: Rule, request: Request):
    _require_admin_token(request)
    if rule_id != body.rule_id:
        raise HTTPException(422)
    values = body.model_dump()
    values["predicates"] = values.pop("all")
    async with ready(request).db.transaction() as session:
        await model_service.lock_models(session)
        await session.execute(
            insert(RiskRule).values(**values).on_conflict_do_update(index_elements=["rule_id"], set_=values)
        )
        await session.execute(BUMP_EPOCH)
    await request.app.state.config.changed()
    return body


@router.get("/models", include_in_schema=False)
async def models(request: Request):
    async with ready(request).db.session() as session:
        rows = await session.scalars(select(ModelVersion).order_by(ModelVersion.created_at, ModelVersion.model_version))
        return [model_service.describe(r) for r in rows]


@router.post("/models/{version}/{event}", include_in_schema=False)
async def promote(version: Opaque, event: Literal["promote", "rollback"], request: Request):
    _require_admin_token(request)
    state = ready(request)
    async with state.db.transaction() as session:
        result = await model_service.swap(session, state.registry, version, rollback=event == "rollback")
        await session.execute(BUMP_EPOCH)
    # A failed commit must leave the previous snapshot intact.
    state.registry.active_snapshot = None
    if hasattr(state, "config"):
        await state.config.changed()
    return result
