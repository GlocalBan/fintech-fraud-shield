import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import lru_cache
from time import perf_counter
from typing import cast

from fastapi import HTTPException
from sqlalchemy import Table, bindparam, false, func, or_, select, text, update
from sqlalchemy import insert as core_insert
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


async def saturated_history(session, history, past, card, device, mail, hour, day):
    # Only the Lua cap signal permits this query. Each value refers to one
    # committed PostgreSQL snapshot, including ties evicted from a full ZSET.
    domain = func.nullif(func.lower(func.btrim(Transaction.features["P_emaildomain"].astext)), "")
    email = domain.concat("|").concat(Transaction.features["addr1"].astext)
    count = func.count
    uid = Transaction.card_uid
    values = (
        (
            await session.execute(
                select(
                    count().filter(card, hour).label("card_tx_count_1h"),
                    count().filter(card, day).label("card_tx_count_24h"),
                    func.sum(Transaction.amount).filter(card, hour).label("card_amount_sum_1h"),
                    func.sum(Transaction.amount).filter(card, day).label("card_amount_sum_24h"),
                    count().filter(device, hour).label("device_tx_count_1h"),
                    count().filter(device, day).label("device_tx_count_24h"),
                    count(uid.distinct()).filter(device, day).label("device_distinct_cards_24h"),
                    count(Transaction.device_id.distinct()).filter(card).label("distinct_devices_per_card_7d"),
                    count(uid.distinct()).filter(mail, day).label("distinct_cards_per_email_24h"),
                    count(uid.distinct()).filter(device, hour).label("distinct_cards_per_device_1h"),
                    count(email.distinct()).filter(card).label("distinct_email_keys_per_card_7d"),
                ).where(*past)
            )
        )
        .mappings()
        .one()
    )
    for key, value in values.items():
        history[key] = float(value or 0) if "amount" in key else value
    history["device_unique_cards_24h"] = history["device_distinct_cards_24h"]
    history["card_amt_sum_24h"] = history["card_amount_sum_24h"]


def history_filters(card_uid, device_id, domain, addr, start_hour, start_day, start_week, now):
    card = Transaction.card_uid == card_uid
    device = Transaction.device_id == device_id if device_id is not None else false()
    mail = (
        (func.lower(func.btrim(Transaction.features["P_emaildomain"].astext)) == domain)
        & (Transaction.features["addr1"].astext == addr)
        if domain is not None
        else false()
    )
    hour = Transaction.tx_timestamp >= start_hour
    day = Transaction.tx_timestamp >= start_day
    before = Transaction.tx_timestamp < now
    shared = (device | mail) & day
    affected = or_(card, shared & before)
    past = (or_(card, shared), Transaction.tx_timestamp >= start_week, before)
    return affected, past, card, device, mail, hour, day


@lru_cache(maxsize=4)
def history_query(has_device, has_domain):
    # Four immutable query shapes. Bind each request's IDs and times at execution.
    affected, past, card, device, mail, _, day = history_filters(
        bindparam("card_uid"),
        bindparam("device_id") if has_device else None,
        bindparam("domain") if has_domain else None,
        bindparam("addr"),
        bindparam("start_hour"),
        bindparam("start_day"),
        bindparam("start_week"),
        bindparam("now"),
    )
    pending = select(ScoringOutbox.transaction_id).join(Transaction).where(~ScoringOutbox.projected, affected).exists()
    rules = (
        select(func.jsonb_agg(cast(Table, RiskRule.__table__).table_valued())).where(RiskRule.enabled).scalar_subquery()
    )
    return select(
        func.count().filter(card).label("card_week"),
        func.count().filter(device, day).label("device_day"),
        func.count().filter(mail, day).label("email_day"),
        pending.label("pending"),
        rules.label("rules"),
        MODEL_REVISION.label("revision"),
    ).where(*past)


async def projected_history(session, store, tx):
    key = email_key(tx.features.get("P_emaildomain"), tx.features.get("addr1"))
    now = tx.tx_timestamp
    params = {
        "card_uid": tx.card_uid,
        "device_id": tx.device_id or None,
        "domain": key.rsplit("|", 1)[0] if key else None,
        "addr": str(tx.features["addr1"]) if key else None,
        "start_hour": now - timedelta(hours=1),
        "start_day": now - timedelta(days=1),
        "start_week": now - timedelta(days=7),
        "now": now,
    }
    # A cardinality check detects Redis loss after durable acknowledgement.
    # Newer committed edges from other cards can already be visible in Redis.
    query = history_query(bool(tx.device_id), bool(key))
    counts = (await session.execute(query, params)).one()
    ruleset = [{**r, "all": r["predicates"]} for r in counts.rules or []]
    fallback = (store.neutral(), ruleset, counts.revision, True)
    if counts.pending and not await project(session, store, history_filters(**params)[0]):
        return fallback

    expected = counts.card_week, counts.device_day, counts.email_day

    def missing(snapshot):
        observed = snapshot["_card_week"], snapshot["device_tx_count_24h"], snapshot["_email_day"]
        return any(
            actual < required and not (snapshot["_cap_mask"] & (1 << i))
            for i, (actual, required) in enumerate(zip(observed, expected, strict=True))
        )

    args = history_args(tx)
    history = await store.velocity(**args, read_only=True, check_projection=True)
    if history is None:
        return fallback
    if missing(history):
        if sum(expected) > 3 * EDGE_CAP:
            raise HTTPException(503)
        past = history_filters(**params)[1]
        rows = await session.scalars(
            select(Transaction).where(*past).order_by(Transaction.tx_timestamp, Transaction.id)
        )
        for prior in rows:
            if await store.velocity(**history_args(prior)) is None:
                return fallback
        history = await store.velocity(**args, read_only=True, check_projection=True)
        if history is None:
            return fallback
        if missing(history):
            raise HTTPException(503)
    # Simultaneous siblings can fill a set without contributing a single
    # eligible event. No fallback is needed if the range is complete.
    observed = history["_card_week"], history["device_tx_count_24h"], history["_email_day"]
    if history["cap_hit"] and any(got >= EDGE_CAP or got < need for got, need in zip(observed, expected, strict=True)):
        await saturated_history(session, history, *history_filters(**params)[1:])
    for private in ("_card_week", "_email_day", "cap_hit", "_cap_mask"):
        del history[private]
    return history, ruleset, counts.revision, False


def scoring_write(review):
    # Cache both INSERT ... WITH shapes. Values and UUID defaults are supplied
    # afresh for each transaction, never shared between concurrent sessions.
    fields: dict = {
        "transaction_id": bindparam("tx_id"),
        "queue_lambda": bindparam("queue_price"),
        "effective_review_ops_cost": bindparam("review_cost"),
    }
    prediction = core_insert(cast(Table, FraudPrediction.__table__)).values(
        **fields,
        model_version=bindparam("registry_version"),
        calibrated_prob=bindparam("prob"),
        decision=bindparam("action"),
        latency_ms=bindparam("elapsed"),
        feature_vector=bindparam("vector"),
        top_reasons=bindparam("reasons"),
    )
    writes = [prediction.cte("prediction")]
    if review:
        writes.append(
            core_insert(cast(Table, ReviewCase.__table__))
            .values(id=func.gen_random_uuid(), transaction_id=fields["transaction_id"])
            .cte("review")
        )
    return (
        core_insert(cast(Table, ScoringOutbox.__table__))
        .values(**fields, request_hash=bindparam("fingerprint"), payload=bindparam("document"))
        .add_cte(*writes)
    )


SCORING_WRITES = {review: scoring_write(review) for review in (True, False)}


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
    await session.execute(
        SCORING_WRITES[action in ("REVIEW", "BLOCK")],
        {
            "tx_id": tx.id,
            "registry_version": current.model_version,
            "prob": prob,
            "action": action,
            "elapsed": result["latency_ms"],
            "vector": row[0].tolist(),
            "reasons": reasons,
            "fingerprint": fingerprint,
            "document": {**result, "_policy": audit},
            "queue_price": audit["queue_lambda"],
            "review_cost": audit["effective_review_ops_cost"],
        },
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
        # Only same-card decisions require serialization until commit. Lua
        # publishes committed edges atomically, but cannot protect an earlier
        # in-flight read from another transaction on the same card.
        card_lock = func.pg_advisory_xact_lock(4061, func.hashtext(body.card_uid))
        tx = await session.scalar(
            insert(Transaction)
            .values(**body.model_dump(), idempotency_key=key)
            .on_conflict_do_nothing()
            .returning(Transaction, card_lock)
        )
        if tx is None:
            # The unique indexes arbitrate the claim without aborting TX1.
            # Scope replay and any missed projection repair to the losing request.
            async with session.begin_nested():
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
