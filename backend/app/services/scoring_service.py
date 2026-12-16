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
from shared.feature_spec import EDGE_CAP, SCHEMA_HASH, email_key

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
        "P_emaildomain": tx.features.get("P_emaildomain"),
        "addr1": tx.features.get("addr1"),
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
    # An acknowledged outbox row can outlive a Redis restart. Check all edge counts in the same read.
    card = Transaction.card_uid == tx.card_uid
    device = Transaction.device_id == tx.device_id if tx.device_id else false()
    key = email_key(tx.features.get("P_emaildomain"), tx.features.get("addr1"))
    mail = (
        (func.lower(func.btrim(Transaction.features["P_emaildomain"].astext)) == key.rsplit("|", 1)[0])
        & (Transaction.features["addr1"].astext == str(tx.features["addr1"]))
        if key
        else false()
    )
    day = Transaction.tx_timestamp >= tx.tx_timestamp - timedelta(days=1)
    affected = or_(card, device, mail & (Transaction.tx_timestamp < tx.tx_timestamp))
    past = (
        or_(card, (device | mail) & day),
        Transaction.tx_timestamp >= tx.tx_timestamp - timedelta(days=7),
        Transaction.tx_timestamp < tx.tx_timestamp,
    )
    hour = Transaction.tx_timestamp >= tx.tx_timestamp - timedelta(hours=1)
    pending = select(ScoringOutbox.transaction_id).join(Transaction).where(~ScoringOutbox.projected, affected).exists()
    rules = (
        select(func.jsonb_agg(cast(Table, RiskRule.__table__).table_valued())).where(RiskRule.enabled).scalar_subquery()
    )
    domain = func.nullif(func.lower(func.btrim(Transaction.features["P_emaildomain"].astext)), "")
    email = domain.concat("|").concat(Transaction.features["addr1"].astext)
    expected = (
        await session.execute(
            select(
                func.count().filter(card, hour),
                func.count().filter(card, day),
                func.count().filter(device, hour),
                func.count().filter(device, day),
                pending,
                rules,
                MODEL_REVISION,
                func.count().filter(card),
                func.count().filter(mail, day),
                # Exact overflow counts ride the existing recovery read. No extra SQL or Redis calls.
                func.count(Transaction.card_uid.distinct()).filter(device, hour),
                func.count(Transaction.card_uid.distinct()).filter(device, day),
                func.count(Transaction.card_uid.distinct()).filter(mail, day),
                func.count(Transaction.device_id.distinct()).filter(card),
                func.count(email.distinct()).filter(card),
                func.sum(Transaction.amount).filter(card, hour),
                func.sum(Transaction.amount).filter(card, day),
            ).where(*past)
        )
    ).one()
    ruleset = [{**r, "all": r["predicates"]} for r in expected[5] or []]
    fallback = (store.neutral(), ruleset, expected[6], True)
    if expected[4] and not await project(session, store, affected):
        return fallback
    keys = ("card_tx_count_1h", "card_tx_count_24h", "device_tx_count_1h", "device_tx_count_24h")

    def consistent(snapshot):
        # At saturation the oldest events have deliberately left the online index.
        return (
            snapshot["_card_week"] == min(expected[7], EDGE_CAP)
            and snapshot["_email_day"] == min(expected[8], EDGE_CAP)
            and snapshot[keys[3]] == min(expected[3], EDGE_CAP)
            and (expected[7] > EDGE_CAP or tuple(snapshot[k] for k in keys[:2]) == expected[:2])
            and (expected[3] > EDGE_CAP or snapshot[keys[2]] == expected[2])
        )

    history = await store.velocity(**history_args(tx), read_only=True, check_projection=True)
    if history is None:
        return fallback
    if not consistent(history):
        # Bound inline recovery. Larger or inconsistent projections require an offline rebuild.
        if expected[7] + expected[3] + expected[8] > 1500:
            raise HTTPException(503)
        rows = await session.scalars(
            select(Transaction).where(*past).order_by(Transaction.tx_timestamp, Transaction.id)
        )
        for prior in rows:
            if await store.velocity(**history_args(prior)) is None:
                return fallback
        history = await store.velocity(**history_args(tx), read_only=True, check_projection=True)
        if history is None:
            return fallback
        if not consistent(history):
            raise HTTPException(503)
    if expected[3] >= EDGE_CAP:
        history.update(
            device_tx_count_1h=expected[2],
            device_tx_count_24h=expected[3],
            distinct_cards_per_device_1h=expected[9],
            device_distinct_cards_24h=expected[10],
            device_unique_cards_24h=expected[10],
        )
    if expected[8] >= EDGE_CAP:
        history["distinct_cards_per_email_24h"] = expected[11]
    if expected[7] >= EDGE_CAP:
        history.update(
            card_tx_count_1h=expected[0],
            card_tx_count_24h=expected[1],
            distinct_devices_per_card_7d=expected[12],
            distinct_email_keys_per_card_7d=expected[13],
            card_amount_sum_1h=float(expected[14] or 0),
            card_amount_sum_24h=float(expected[15] or 0),
            card_amt_sum_24h=float(expected[15] or 0),
        )
    del history["_card_week"], history["_email_day"]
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
    audit = policy_audit(prob, amount, rule, queue_lambda, guard, state.registry)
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
    return result, shadow, row, rule, degraded, queue_lambda, guard, audit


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
        mail = email_key(body.features.P_emaildomain, body.features.addr1)
        if mail:
            locks.append(func.pg_advisory_xact_lock(4063, func.hashtext(mail)))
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
            return (
                {k: v for k, v in event.payload.items() if k not in ("_policy", "_shadow")},
                degraded,
                event.payload.get("_policy", {}),
            )
        result, shadow, row, rule, degraded, queue_lambda, guard, audit = await predict(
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
    return result, degraded, audit
