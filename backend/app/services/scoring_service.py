import asyncio
import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import lru_cache
from time import perf_counter
from typing import cast
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import Table, bindparam, false, func, or_, select
from sqlalchemy import insert as core_insert
from sqlalchemy.dialects.postgresql import insert

from backend.app.db.models import FraudPrediction, ModelVersion, ReviewCase, ScoringOutbox, Transaction
from backend.app.ml.serving import weights_of
from backend.app.services.exploration import evaluate_exploration
from backend.app.services.model_service import artifact, policy_audit
from backend.app.services.rule_engine import guard_reason, match_rule
from shared.feature_spec import EDGE_CAP, SCHEMA_HASH, email_key

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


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


INLINE_LIMIT = 5


async def project(db, store, condition, batcher, repairs, *, sweep=False):
    # PostgreSQL owns the work list. Release the read session before Redis I/O.
    limit = 100 if sweep else INLINE_LIMIT - len(repairs)
    if not limit:
        return True
    query = select(ScoringOutbox, Transaction).join(Transaction).where(~ScoringOutbox.projected, condition)
    if sweep:
        query = query.order_by(ScoringOutbox.created_at, Transaction.id)
    else:
        query = query.order_by(Transaction.tx_timestamp, Transaction.id)
    async with db.session() as session:
        rows = (await session.execute(query.limit(limit))).all()
    for event, tx in rows:
        if tx.id in repairs:
            continue
        result = await store.velocity(**history_args(tx), decision=event.payload.get("decision"), repair=True)
        if result is None:
            return False
        # An absent receipt means the original projection is unconfirmed. The
        # repair bit survives a crash between EVALSHA and the database ACK.
        recovered = result["_repaired"]
        repairs[tx.id] = recovered
        batcher.enqueue_nowait(tx.id, recovered=recovered)
    return True


async def saturated_history(session, history, past, card, device, mail, hour, day):
    # Use SQL for saturated sets or exhausted repair budgets. Each value refers to one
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
    valid = (
        select(ModelVersion.config_epoch)
        .where(ModelVersion.state == "CHAMPION", ModelVersion.schema_hash == SCHEMA_HASH)
        .scalar_subquery()
    )
    return select(
        func.count().filter(card).label("card_week"),
        func.count().filter(device, day).label("device_day"),
        func.count().filter(mail, day).label("email_day"),
        pending.label("pending"),
        valid.label("valid"),
    ).where(*past)


async def projected_history(db, store, tx, history, owner, batcher, repairs):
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
    query = history_query(bool(tx.device_id), bool(key))
    async with db.session() as session:
        counts = (await session.execute(query, params)).one()
    if counts.valid is None:
        raise HTTPException(503, "SCHEMA_HASH_MISMATCH")
    fallback = (store.neutral(), True, counts.valid)
    if history is None:
        return fallback
    args = history_args(tx)

    async def refresh():
        return await store.velocity(**args, read_only=True, check_projection=True, owner=owner)

    if counts.pending:
        if not await project(db, store, history_filters(**params)[0], batcher, repairs):
            return fallback
        history = await refresh()
        if history is None:
            return fallback
        if history.get("_busy"):
            raise HTTPException(503)
    expected = counts.card_week, counts.device_day, counts.email_day

    def missing(snapshot):
        observed = snapshot["_card_week"], snapshot["device_tx_count_24h"], snapshot["_email_day"]
        return any(
            actual < required and not (snapshot["_cap_mask"] & (1 << i))
            for i, (actual, required) in enumerate(zip(observed, expected, strict=True))
        )

    if missing(history) and not counts.pending and sum(expected) <= INLINE_LIMIT:
        past = history_filters(**params)[1]
        async with db.session() as session:
            rows = (
                await session.scalars(
                    select(Transaction)
                    .where(*past)
                    .order_by(Transaction.tx_timestamp, Transaction.id)
                    .limit(INLINE_LIMIT)
                )
            ).all()
        for prior in rows:
            if await store.velocity(**history_args(prior)) is None:
                return fallback
        history = await refresh()
        if history is None:
            return fallback
        if history.get("_busy"):
            raise HTTPException(503)
    observed = history["_card_week"], history["device_tx_count_24h"], history["_email_day"]
    if missing(history) or (
        history["cap_hit"] and any(got >= EDGE_CAP or got < need for got, need in zip(observed, expected, strict=True))
    ):
        async with db.session() as session:
            await saturated_history(session, history, *history_filters(**params)[1:])
    for private in ("_card_week", "_email_day", "cap_hit", "_cap_mask", "_config_token", "_config_epoch"):
        del history[private]
    return history, False, counts.valid


def scoring_write(review):
    # The claim supplies the only possible row for all dependent inserts.
    # A uniqueness loser cannot create a prediction, case or outbox entry.
    table = cast(Table, Transaction.__table__)
    claim = (
        insert(table)
        .values(
            id=bindparam("tx_id"),
            idempotency_key=bindparam("idem"),
            external_tx_id=bindparam("external"),
            amount=bindparam("usd"),
            card_uid=bindparam("card"),
            device_id=bindparam("device"),
            tx_timestamp=bindparam("stamp"),
            features=bindparam("core"),
        )
        .on_conflict_do_nothing()
        .returning(table.c.id, func.pg_advisory_xact_lock(4061, func.hashtext(table.c.card_uid)))
        .cte("claim")
    )

    def dependent(model, **values):
        t = cast(Table, model.__table__)
        return core_insert(t).from_select(
            ["transaction_id", *values],
            select(claim.c.id, *(bindparam(key, type_=t.c[name].type) for name, key in values.items())),
            include_defaults=False,
        )

    fields = {"queue_lambda": "queue_price", "effective_review_ops_cost": "review_cost"}
    prediction = dependent(
        FraudPrediction,
        model_version="registry_version",
        calibrated_prob="prob",
        decision="action",
        raw_decision="original_action",
        is_explored="routed",
        logged_propensity="propensity",
        exploration_policy_version="exp_version",
        latency_ms="elapsed",
        feature_vector="vector",
        top_reasons="reasons",
        **fields,
    )
    writes = [prediction.cte("prediction")]
    if review:
        writes.append(
            core_insert(cast(Table, ReviewCase.__table__))
            .from_select(
                ["id", "transaction_id", "case_source"],
                select(func.gen_random_uuid(), claim.c.id, bindparam("source", type_=ReviewCase.case_source.type)),
            )
            .cte("review")
        )
    return (
        dependent(
            ScoringOutbox,
            request_hash="fingerprint",
            payload="document",
            traceparent="trace",
            chronon_snapshot="snapshot",
            **fields,
        )
        .add_cte(*writes)
        .returning(ScoringOutbox.transaction_id)
    )


SCORING_WRITES = {review: scoring_write(review) for review in (True, False)}


async def predict(config, state, tx, history, degraded, started):
    current, role, shadow = config.models.champion, config.models.role, config.models.challenger
    rules = config.rules
    queue_lambda = history.pop("_queue_lambda", 0.0)
    row = state.registry.vector(tx.features, history)
    amount = float(tx.amount)
    rule = match_rule({"amount": amount, **history}, rules)
    prob = await asyncio.to_thread(state.registry.predict, role, row)
    guard = guard_reason(amount, history, degraded)
    audit = policy_audit(prob, amount, rule, queue_lambda, guard, state.registry)
    ensemble = (
        state.registry.members[role].ensemble
        if hasattr(state.registry, "members")
        else state.registry.ensemble
        if role == "champion"
        else None
    )
    if ensemble is not None:
        weights = weights_of(ensemble)
        audit.update(
            blend_weight=weights[0],
            blend_weights=weights,
            explanation_components=[k for k, w in zip(("LightGBM", "XGBoost", "TabResNet"), weights, strict=True) if w],
        )
    audit.update(degraded_mode=degraded)
    source = "rule" if rule is not None else "model"
    assignment = evaluate_exploration(tx.external_tx_id, amount, audit["action"], source, state.settings)
    action = assignment.decision
    reasons = [] if action == "APPROVE" else await asyncio.to_thread(state.registry.reasons, role, row, action)
    result = {
        "transaction_id": str(tx.id),
        "calibrated_prob": prob,
        "decision": action,
        "latency_ms": (perf_counter() - started) * 1000,
        "model_version": current.model_version,
        "schema_hash": SCHEMA_HASH,
    }
    return result, shadow, row, rule, queue_lambda, guard, audit, reasons, assignment


async def score(state, body, key, traceparent: str):
    started = perf_counter()
    tx = Transaction(**body.model_dump(), id=uuid4(), idempotency_key=key)
    owner = tx.id.hex
    history = None
    leased = False
    try:
        # Lease acquisition and snapshot share one Lua command. A failed worker
        # cannot pin a card after expiry, or release its successor's lease.
        while True:
            history = await state.store.velocity(**history_args(tx), read_only=True, check_projection=True, owner=owner)
            if history is None or not history.get("_busy"):
                break
            if perf_counter() - started > 10:
                raise HTTPException(503)
            await asyncio.sleep(0.01)
        leased = history is not None
        token = history["_config_token"] if leased else None
        epoch = history["_config_epoch"] if leased else None
        repairs: dict = {}
        history, degraded, db_epoch = await projected_history(
            state.db, state.store, tx, history, owner, state.projection_batcher, repairs
        )
        config = await state.config.resolve(token, epoch, db_epoch)
        result, shadow, row, rule, queue_lambda, guard, audit, reasons, assignment = await predict(
            config, state, tx, history, degraded, started
        )
        payload = body.model_dump(mode="json")
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        if leased and perf_counter() - started >= 25:
            raise HTTPException(503)
        action = result["decision"]
        vector = row[0].tolist()
        document = {**result, "_policy": audit}
        snapshot = None
        if state.settings.chronon_snapshot_enabled:
            # Preserve the precise float32 input. Replay joins raw columns on transaction_id.
            snapshot = {
                "schema_hash": SCHEMA_HASH,
                "tx_ts": tx.tx_timestamp.isoformat(),
                "card_uid": tx.card_uid,
                "amount": float(tx.amount),
                "features_16": vector,
            }
        eligible = assignment.logged_propensity < 1
        async with state.db.transaction() as session:
            claimed = await session.scalar(
                SCORING_WRITES[action in ("REVIEW", "BLOCK")],
                {
                    "tx_id": tx.id,
                    "idem": key,
                    "external": tx.external_tx_id,
                    "usd": tx.amount,
                    "card": tx.card_uid,
                    "device": tx.device_id,
                    "stamp": tx.tx_timestamp,
                    "core": tx.features,
                    "registry_version": result["model_version"],
                    "prob": result["calibrated_prob"],
                    "action": action,
                    "elapsed": result["latency_ms"],
                    "vector": vector,
                    "original_action": audit["action"],
                    "routed": assignment.is_explored,
                    "propensity": assignment.logged_propensity,
                    "exp_version": state.settings.exploration_policy_version if eligible else None,
                    "source": "exploration" if assignment.is_explored else "policy",
                    "reasons": reasons,
                    "fingerprint": fingerprint,
                    "document": document,
                    "trace": traceparent,
                    "snapshot": snapshot,
                    "queue_price": audit["queue_lambda"],
                    "review_cost": audit["effective_review_ops_cost"],
                },
            )
            if claimed is None:
                async with session.begin_nested():
                    event = await session.scalar(
                        select(ScoringOutbox)
                        .join(Transaction)
                        .where(Transaction.idempotency_key == key, Transaction.external_tx_id == body.external_tx_id)
                    )
                    if event is None or event.request_hash != fingerprint:
                        raise HTTPException(409)
        if claimed is None:
            prior = event.payload.get("_policy", {})
            repaired = (
                event.projected
                or event.transaction_id in repairs
                or await project(
                    state.db, state.store, Transaction.id == event.transaction_id, state.projection_batcher, repairs
                )
            )
            return (
                {k: event.payload[k] for k in result},
                bool(prior.get("degraded_mode")) or repairs.get(event.transaction_id, False) or not repaired,
                prior,
            )

        if eligible:
            state.scoring_metrics.exploration(assignment)
        try:
            if not degraded:
                degraded = await state.store.velocity(**history_args(tx), decision=action, owner=owner) is None
                leased = degraded
                if degraded:
                    state.projection_batcher.enqueue_nowait(tx.id, failed=True)
                else:
                    state.projection_batcher.enqueue_nowait(tx.id)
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
                        (audit["action"], float(result["calibrated_prob"])),
                    )
                except Exception:  # noqa: BLE001 - cannot invalidate a committed score
                    state.shadow.failed()
        return result, degraded, audit
    finally:
        if leased:
            await state.store.release(tx.card_uid, owner)
