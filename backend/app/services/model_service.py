import json
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert

from backend.app.db.models import ModelVersion, RiskRule
from backend.app.ml.serving import ROLES
from shared.decision_policy import SPEC, evaluate_decision
from shared.feature_spec import ROOT, SCHEMA_HASH

MACHINES = {
    name: json.loads((ROOT / f"contracts/state-machines/{name}.json").read_text(encoding="utf-8"))
    for name in ("review-case-state", "model-lifecycle")
}


def policy_audit(prob, amount, rule):
    decision = evaluate_decision(prob, amount)
    return {
        "policy_version": SPEC["policy_version"],
        "model_action": decision.action,
        "action": rule["action"] if rule else decision.action,
        "rule_id": rule["rule_id"] if rule else None,
        "expected_losses": decision.expected_losses,
        "effective_breakpoints": decision.effective_breakpoints,
    }


def transition(machine, state, event):
    for edge in MACHINES[machine]["transitions"]:
        if edge["from"] == state and edge["event"] == event:
            return edge["to"]
    raise HTTPException(409)


async def lock_models(session):
    await session.execute(text("SELECT pg_advisory_xact_lock(406, 1)"))


async def seed(session, registry):
    await lock_models(session)
    if not await session.scalar(select(ModelVersion.model_version).limit(1)):
        for role in ROLES:
            uri = registry.uris[role]
            # Preserve v1.0 diagnostic columns for API compatibility only.
            thresholds = registry.meta["thresholds"][role]
            session.add(
                ModelVersion(
                    model_version=registry.meta[role + "_family"] + "-" + uri.split("#")[1][:16],
                    artifact_uri=uri,
                    state=role.upper(),
                    schema_hash=SCHEMA_HASH,
                    threshold_review=thresholds["threshold_review"],
                    threshold_block=thresholds["threshold_block"],
                )
            )
    # Policy v1 enables no hard rules. Templates are inert until explicitly configured.
    for key, priority, action in (("HARD_BLOCK", 0, "BLOCK"), ("FORCE_REVIEW", 1, "REVIEW")):
        await session.execute(
            insert(RiskRule)
            .values(
                rule_id=key,
                priority=priority,
                action=action,
                enabled=False,
                predicates=[{"field": "amount", "op": "gte", "value": 1000000}],
            )
            .on_conflict_do_nothing()
        )


def artifact(model, registry):
    if model.schema_hash != SCHEMA_HASH:
        raise HTTPException(503, "SCHEMA_HASH_MISMATCH")
    for role, uri in registry.uris.items():
        if model.artifact_uri == uri:
            return role
    raise HTTPException(503)


async def active(session, registry):
    result = await session.scalars(select(ModelVersion).where(ModelVersion.state.in_(("CHAMPION", "CHALLENGER"))))
    models = {model.state: model for model in result}
    if "CHAMPION" not in models:
        raise HTTPException(503)
    current = models["CHAMPION"]
    return current, artifact(current, registry), models.get("CHALLENGER")


def describe(model):
    return {
        "model_version": model.model_version,
        "state": model.state,
        "schema_hash": model.schema_hash,
        "threshold_review": model.threshold_review,
        "threshold_block": model.threshold_block,
    }


async def swap(session, registry, version, rollback=False):
    await lock_models(session)
    old, _, new = await active(session, registry)
    if new is None or new.model_version != version:
        raise HTTPException(409)
    if rollback and not new.model_version.startswith("rollback-"):
        raise HTTPException(409)
    if artifact(new, registry) not in registry.explainers:
        raise HTTPException(503)
    old.state = transition("model-lifecycle", old.state, "retire")
    await session.flush()
    new.state = transition("model-lifecycle", new.state, "promote")
    await session.flush()
    # RETIRED is terminal. The previous weights get a distinct, rollback-ready version.
    replacement = ModelVersion(
        model_version=f"rollback-{uuid4().hex}",
        artifact_uri=old.artifact_uri,
        schema_hash=old.schema_hash,
        state="CANDIDATE",
        threshold_review=old.threshold_review,
        threshold_block=old.threshold_block,
    )
    session.add(replacement)
    await session.flush()
    replacement.state = transition("model-lifecycle", replacement.state, "assign_shadow")
    await session.flush()
    return {"champion": describe(new), "challenger": describe(replacement)}
