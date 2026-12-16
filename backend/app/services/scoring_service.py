import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from time import perf_counter
from typing import cast

from fastapi import HTTPException
from sqlalchemy import Table, bindparam, false, func, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert

from backend.app.db.models import FraudPrediction, ReviewCase, RiskRule, ScoringOutbox, Transaction
from backend.app.ml.serving import weights_of
from backend.app.services.model_service import MODEL_REVISION, artifact, policy_audit, scoring_models
from backend.app.services.rule_engine import guard_reason, match_rule
from shared.feature_spec import SCHEMA_HASH

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

# One parameterized Core statement. Skip a second WAL write if a retry repaired it.
MARK_PROJECTED = (
    update(cast(Table, ScoringOutbox.__table__))
    .where(ScoringOutbox.transaction_id == bindparam("tx_id"), ~ScoringOutbox.projected)
    .values(projected=True)
)


def history_args(tx):
    age = tx.tx_timestamp - EPOCH
    return {
        "external_tx_id": tx.external_tx_id,
        "tx_ts": Decimal(age.days * 86400 + age.seconds) + Decimal(age.microseconds) / 1000000,
        "amount": tx.amount,
        "card_uid": tx.card_uid,
        "device_id": tx.device_id,
    }


def rule_dict(rule):
    return {
        "rule_id": rule.rule_id,
        "priority": rule.priority,
        "enabled": rule.enabled,
        "all": rule.predicates,
        "action": rule.action,
    }


async def project(session, store, condition):
    # Serialize retries with the post-commit publisher. A crash between Lua and SQL is idempotent.
    pending = (
        select(ScoringOutbox, Transaction)
        .join(Transaction)
        .where(~ScoringOutbox.projected, condition)
        .order_by(Transaction.tx_timestamp, Transaction.id)
        .with_for_update(of=ScoringOutbox)
    )
    for event, tx in (await session.execute(pending)).all():
        if await store.velocity(**history_args(tx), decision=event.payload.get("decision")) is None:
            return False
        event.projected = True
    return True


async def projected_history(session, store, tx):
    # An acknowledged outbox row can outlive a Redis restart. Check the two model horizons.
    card = Transaction.card_uid == tx.card_uid
    device = Transaction.device_id == tx.device_id if tx.device_id else false()
    affected = or_(card, device)
    past = (
        affected,
        Transaction.tx_timestamp >= tx.tx_timestamp - timedelta(days=1),
        Transaction.tx_timestamp < tx.tx_timestamp,
    )
    hour = Transaction.tx_timestamp >= tx.tx_timestamp - timedelta(hours=1)
    pending = select(ScoringOutbox.transaction_id).join(Transaction).where(~ScoringOutbox.projected, affected).exists()
    rules = (
        select(func.jsonb_agg(cast(Table, RiskRule.__table__).table_valued())).where(RiskRule.enabled).scalar_subquery()
    )
    expected = (
        await session.execute(
            select(
                func.count().filter(card, hour),
                func.count().filter(card),
                func.count().filter(device, hour),
                func.count().filter(device),
                pending,
                rules,
                MODEL_REVISION,
            ).where(*past)
        )
    ).one()
    ruleset = [{**r, "all": r["predicates"]} for r in expected[5] or []]
    fallback = (store.neutral(), ruleset, expected[6], True)
    if expected[4] and not await project(session, store, affected):
        return fallback
    keys = ("card_tx_count_1h", "card_tx_count_24h", "device_tx_count_1h", "device_tx_count_24h")
    history = await store.velocity(**history_args(tx), read_only=True)
    if history is None:
        return fallback
    if tuple(history[k] for k in keys) != expected[:4]:
        # Bound inline recovery. Larger or inconsistent projections require an offline rebuild.
        if expected[1] + expected[3] > 1000:
            raise HTTPException(503)
        rows = await session.scalars(
            select(Transaction).where(*past).order_by(Transaction.tx_timestamp, Transaction.id)
        )
        for prior in rows:
            if await store.velocity(**history_args(prior)) is None:
                return fallback
        history = await store.velocity(**history_args(tx), read_only=True)
        if history is None:
            return fallback
        if tuple(history[k] for k in keys) != expected[:4]:
            raise HTTPException(503)
    return history, ruleset, expected[6], False


async def predict(session, state, tx, fingerprint, started):
    history, rules, revision, degraded = await projected_history(session, state.store, tx)
    models = await scoring_models(session, state.registry, revision)
    current, role, shadow = models.champion, models.role, models.challenger
    queue_lambda = history.pop("_queue_lambda", 0.0)
    row = state.registry.vector(tx.features, history)
    amount = float(tx.amount)
    rule = match_rule({"amount": amount, **history}, rules)
    prob = await asyncio.to_thread(state.registry.predict, role, row)
    guard = guard_reason(amount, history, degraded)
    audit = policy_audit(prob, amount, rule, queue_lambda, guard)
    snapshot = {key: audit[key] for key in ("queue_lambda", "effective_review_ops_cost")}
    if role == "champion" and state.registry.ensemble is not None:
        weights = weights_of(state.registry.ensemble)
        audit.update(
            blend_weight=weights[0],
            blend_weights=weights,
            explanation_components=[k for k, w in zip(("LightGBM", "XGBoost", "TabResNet"), weights, strict=True) if w],
        )
    audit.update(degraded_mode=degraded)
    action = audit["action"]
    reasons = [] if action == "APPROVE" else await asyncio.to_thread(state.registry.reasons, role, row, action)
    result = {
        "transaction_id": str(tx.id),
        "calibrated_prob": prob,
        "decision": action,
        "latency_ms": (perf_counter() - started) * 1000,
        "model_version": current.model_version,
        "schema_hash": SCHEMA_HASH,
    }
    # The prediction, optional case and replay payload use one PostgreSQL statement.
    prediction = insert(FraudPrediction).values(
        transaction_id=tx.id,
        model_version=current.model_version,
        calibrated_prob=prob,
        decision=action,
        latency_ms=result["latency_ms"],
        feature_vector=row[0].tolist(),
        top_reasons=reasons,
        **snapshot,
    )
    writes = [prediction.cte("prediction")]
    if action in ("REVIEW", "BLOCK"):
        writes.append(insert(ReviewCase).values(transaction_id=tx.id).cte("review"))
    await session.execute(
        insert(ScoringOutbox)
        .values(transaction_id=tx.id, request_hash=fingerprint, payload={**result, "_policy": audit}, **snapshot)
        .add_cte(*writes)
    )
    return result, shadow, row, rule, degraded, queue_lambda, guard


async def score(state, body, key):
    started = perf_counter()
    payload = body.model_dump(mode="json")
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    async with state.db.transaction() as session:
        # Both identity constraints are arbiters. A losing insert waits for the winner to commit.
        # Lock affected histories only for a successful insert. Always card before device.
        locks = [func.pg_advisory_xact_lock(4061, func.hashtext(body.card_uid))]
        if body.device_id:
            locks.append(func.pg_advisory_xact_lock(4062, func.hashtext(body.device_id)))
        tx = await session.scalar(
            insert(Transaction)
            .values(**body.model_dump(), idempotency_key=key)
            .on_conflict_do_nothing()
            .returning(Transaction, *locks)
        )
        if tx is None:
            event = await session.scalar(
                select(ScoringOutbox)
                .join(Transaction)
                .where(Transaction.idempotency_key == key, Transaction.external_tx_id == body.external_tx_id)
            )
            if event is None or event.request_hash != fingerprint:
                raise HTTPException(409)
            degraded = bool(event.payload.get("_policy", {}).get("degraded_mode"))
            if not event.projected:
                repaired = await project(session, state.store, Transaction.id == event.transaction_id)
                degraded = degraded or not repaired
            return {k: v for k, v in event.payload.items() if k not in ("_policy", "_shadow")}, degraded
        result, shadow, row, rule, degraded, queue_lambda, guard = await predict(
            session, state, tx, fingerprint, started
        )

    # Project only committed events. Finish the marker before the shadow worker
    # updates the same outbox row. On failure the replay path repairs projection.
    try:
        if not degraded:
            degraded = await state.store.velocity(**history_args(tx), decision=result["decision"]) is None
            async with state.db.transaction() as post:
                if degraded:
                    # TX1 already committed a decision with valid history. Preserve it on retry.
                    await post.execute(
                        text("""UPDATE scoring_outbox SET payload =
                           jsonb_set(payload, '{_policy,degraded_mode}', 'true'::jsonb)
                           WHERE transaction_id=:tx_id"""),
                        {"tx_id": tx.id},
                    )
                else:
                    await post.execute(MARK_PROJECTED, {"tx_id": tx.id})
    finally:
        if shadow is not None:
            try:
                state.shadow.submit(
                    tx.id,
                    shadow.model_version,
                    artifact(shadow, state.registry),
                    row,
                    float(tx.amount),
                    rule,
                    queue_lambda,
                    guard,
                )
            except Exception:  # noqa: BLE001 - queue failure cannot invalidate a committed score
                state.shadow.failed()
    return result, degraded
