import json
from dataclasses import dataclass
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import String, func, literal_column, select, text
from sqlalchemy.dialects.postgresql import insert

from backend.app.db.models import ModelVersion, RiskRule
from backend.app.ml.portable import escalate
from backend.app.ml.serving import ROLES, Estimate
from shared.decision_policy import POLICY, SPEC, evaluate_decision
from shared.feature_spec import ROOT, SCHEMA_HASH

MACHINES = {
    name: json.loads((ROOT / f"contracts/state-machines/{name}.json").read_text(encoding="utf-8"))
    for name in ("review-case-state", "model-lifecycle")
}


def policy_audit(prob, amount, rule, queue_lambda=0.0, guard=None, registry=None):
    decision = evaluate_decision(prob, amount, lambda_queue_penalty=queue_lambda)
    action = rule["action"] if rule else decision.action
    uncertainty = {}
    if isinstance(prob, Estimate):
        width = prob.upper - prob.lower
        adjusted = escalate(action, amount, width, registry.delta) if registry.use_va and not rule else action
        uncertainty = {
            "venn_abers_p0": prob.lower,
            "venn_abers_p1": prob.upper,
            "venn_abers_width": width,
            "venn_abers_point": prob.upper / (1 + width),
            "uncertainty_escalated": adjusted != action,
        }
        action = adjusted
    return {
        **uncertainty,
        "policy_version": SPEC["policy_version"],
        "model_action": decision.action,
        "action": "REVIEW" if guard and action == "APPROVE" else action,
        "queue_lambda": queue_lambda,
        "effective_review_ops_cost": POLICY.review_ops_cost + queue_lambda,
        "guard": guard,
        "rule_action": rule["action"] if rule else None,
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


def identity(family, uri):
    return family + "-" + uri.split("#")[1][:16]


async def upgrade_rc1(session, registry):
    # Only the exact, untouched seed pair is eligible. Retired history and
    # rollback-* identities are durable evidence of a prior operator decision.
    rows = (await session.scalars(select(ModelVersion).limit(3))).all()
    by_state = {r.state: r for r in rows}
    if len(rows) != 2 or set(by_state) != {"CHAMPION", "CHALLENGER"}:
        return
    old, shadow = by_state["CHAMPION"], by_state["CHALLENGER"]
    if any(
        model.schema_hash != SCHEMA_HASH or model.artifact_uri != uri or model.model_version != identity(family, uri)
        for model, family, uri in (
            (old, "LightGBM", registry.baseline_uri),
            (shadow, "XGBoost", registry.uris["challenger"]),
        )
    ):
        return
    shadow.state = transition("model-lifecycle", shadow.state, "retire")
    await session.flush()
    uri = registry.uris["champion"]
    version = identity(registry.meta["release_v20"]["primary"], uri)
    candidate = ModelVersion(
        model_version=version,
        state="CANDIDATE",
        schema_hash=SCHEMA_HASH,
        artifact_uri=uri,
        threshold_review=old.threshold_review,
        threshold_block=old.threshold_block,
    )
    session.add(candidate)
    await session.flush()
    candidate.state = transition("model-lifecycle", candidate.state, "assign_shadow")
    await session.flush()
    await swap(session, registry, version)


async def sync_active_bundle_registry(session, registry):
    """Serialize empty-database seeding and same-schema upgrades across Uvicorn workers."""
    await seed(session, registry)
    await active(session, registry)


async def seed(session, registry):
    await lock_models(session)
    if not await session.scalar(select(ModelVersion.model_version).limit(1)):
        for role in ROLES:
            uri = registry.uris[role]
            family = registry.meta[role + "_family"]
            if role == "champion" and registry.meta.get("blend_v20"):
                family = registry.meta["release_v20"]["primary"]
            # Preserve v1.0 diagnostic columns for API compatibility only.
            thresholds = registry.meta["thresholds"][role]
            session.add(
                ModelVersion(
                    model_version=identity(family, uri),
                    artifact_uri=uri,
                    state=role.upper(),
                    schema_hash=SCHEMA_HASH,
                    threshold_review=thresholds["threshold_review"],
                    threshold_block=thresholds["threshold_block"],
                )
            )
    elif registry.ensemble is not None:
        await upgrade_rc1(session, registry)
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
    if model.artifact_uri == registry.baseline_uri:
        return "baseline"
    raise HTTPException(503)


@dataclass(frozen=True)
class ScoringModel:
    model_version: str
    schema_hash: str
    artifact_uri: str


@dataclass(frozen=True)
class ActiveSnapshot:
    revision: tuple
    champion: ScoringModel
    role: str
    challenger: ScoringModel | None


# Piggyback row identities on the existing history read. PostgreSQL changes xmin on
# every UPDATE, including external schema fixes and swaps from other API replicas.
_XMIN = literal_column("model_versions.xmin::text", String)
_LIVE = ModelVersion.state.in_(("CHAMPION", "CHALLENGER"))
MODEL_REVISION = (
    select(func.jsonb_object_agg(ModelVersion.state, func.jsonb_build_array(ModelVersion.model_version, _XMIN)))
    .where(_LIVE)
    .scalar_subquery()
)


async def scoring_models(session, registry, revision):
    cached = registry.active_snapshot
    key = tuple(sorted((state, *pair) for state, pair in (revision or {}).items()))
    if cached is not None and cached.revision == key:
        return cached
    # Only immutable, validated data crosses session boundaries. Read the actual
    # revision with the metadata in case an admin committed between statements.
    rows = (await session.execute(select(ModelVersion, _XMIN).where(_LIVE))).all()
    models = {m.state: ScoringModel(m.model_version, m.schema_hash, m.artifact_uri) for m, _ in rows}
    if "CHAMPION" not in models:
        raise HTTPException(503)
    current = models["CHAMPION"]
    snapshot = ActiveSnapshot(
        tuple(sorted((m.state, m.model_version, xmin) for m, xmin in rows)),
        current,
        artifact(current, registry),
        models.get("CHALLENGER"),
    )
    if registry.active_snapshot is cached:
        registry.active_snapshot = snapshot
    return snapshot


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
    role = artifact(new, registry)
    if ("champion" if role == "baseline" else role) not in registry.explainers:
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
