"""Read-only, bounded HOLD monitoring of consumed scores and local scoring-time features."""

import asyncio
import json
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp  # type: ignore[import-untyped]
from sqlalchemy import select

from backend.app.db.models import ConsumedScoringEvent, FraudPrediction
from backend.app.workers import database
from ml.src.reference import load_reference
from shared.feature_spec import ROOT, SCHEMA_HASH, load_feature_spec


def amount_metrics(reference, current):
    os.environ.setdefault("DO_NOT_TRACK", "1")
    from evidently import DataDefinition, Dataset, Report  # type: ignore[import-untyped]
    from evidently.metrics import ValueDrift  # type: ignore[import-untyped]

    def normalized(values):
        values = np.asarray(values, dtype=np.float64)
        valid = values[np.isfinite(values)]
        if not valid.size or (valid < 0).any():
            raise ValueError("Invalid amount distribution")
        return np.log1p(valid)

    ref, cur = normalized(reference), normalized(current)
    # Freeze reference deciles, merging ties. Outer bins include unseen extremes.
    edges = np.unique(np.quantile(ref, np.arange(1, 10) / 10))

    def proportions(values):
        counts = np.bincount(np.searchsorted(edges, values), minlength=len(edges) + 1)
        probabilities = np.maximum(counts / len(values), 1e-6)
        return probabilities / probabilities.sum()

    p, q = proportions(ref), proportions(cur)
    psi = float(np.sum((q - p) * np.log(q / p)))

    def dataset(values):
        return Dataset.from_pandas(
            pd.DataFrame({"log_amount": values}), data_definition=DataDefinition(numerical_columns=["log_amount"])
        )

    snapshot = Report([ValueDrift(column="log_amount", method="ks")]).run(
        reference_data=dataset(ref), current_data=dataset(cur)
    )
    return psi, float(snapshot.dict()["metrics"][0]["value"])


def compare(meta, reference, current, ref_scores, scores):
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    ref_scores = np.asarray(ref_scores, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    spec = load_feature_spec(meta["schema_hash"])
    order = spec.contract["x-model-feature-order"]
    if order != meta["feature_order"]:
        raise ValueError("Unexpected feature order")
    for matrix, prob in ((reference, ref_scores), (current, scores)):
        if (
            matrix.shape != (len(prob), len(order))
            or not len(prob)
            or not np.isfinite(prob).all()
            or (prob < 0).any()
            or (prob > 1).any()
        ):
            raise ValueError("Invalid drift sample")

    missing = {}
    velocity = {}
    cold_start = {}
    for i, name in enumerate(order):
        a, b = reference[:, i], current[:, i]
        default = meta["imputation_defaults"].get(name)

        def rate(values, default=default):
            mask = ~np.isfinite(values)
            if default is not None:
                mask |= values == default
            return mask.mean()

        missing[name] = float(rate(b) - rate(a))
        if name in spec.model_columns:
            empty = spec.contract["x-velocity"]["empty_value"]
            cold_start[name] = float(np.mean(b == empty) - np.mean(a == empty))
            left, right = a[np.isfinite(a)], b[np.isfinite(b)]
            velocity[name] = float(ks_2samp(left, right).statistic) if left.size and right.size else None

    amount = order.index("TransactionAmt")
    psi, pvalue = amount_metrics(reference[:, amount], current[:, amount])
    return {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "missing_delta": missing,
        "cold_start_delta": cold_start,
        "velocity_ks": velocity,
        "amount_psi": psi,
        "amount_ks_p": pvalue,
        "score_ks": float(ks_2samp(ref_scores, scores).statistic),
        "policy_version": meta.get("policy_version", "1.0"),
        "promotion_status": meta.get("promotion_status", "HOLD_MODEL_PROMOTION"),
        "non_gating_while_hold": meta.get("promotion_status", "HOLD_MODEL_PROMOTION") == "HOLD_MODEL_PROMOTION",
    }


def render(result, source):
    lines = [
        f"# Drift monitoring - {result['promotion_status']}",
        "",
        f"policy_version = `{result['policy_version']}` · promotion_status = `{result['promotion_status']}`",
        "",
        f"{source} - {result['current_rows']} consumed events vs {result['reference_rows']} IEEE-CIS holdout rows.",
        f"Champion baseline - schema_hash `{SCHEMA_HASH}` - Evidently {version('evidently')}.",
        "",
        "## Schema, missingness and entity velocity",
        "",
        (
            "Delta missing is current minus reference in percentage points. Missing includes non-finite values "
            "and metadata imputation sentinels. The zero-rate delta counts velocity defaults separately, including legitimate cold starts. KS D uses finite observations."
        ),
        "",
        "| Model input | Delta missing (pp) | Delta zero (pp) | Velocity KS D |",
        "|---|---:|---:|---:|",
    ]
    for name, delta in result["missing_delta"].items():
        ks = result["velocity_ks"].get(name)
        value = "n/a" if ks is None else f"{ks:.4f}"
        zero = result["cold_start_delta"].get(name)
        change = "n/a" if zero is None else f"{zero * 100:+.2f}"
        lines.append(f"| `{name}` | {delta * 100:+.2f} | {change} | {value} |")
    lines.extend(
        [
            "",
            "## Monetary drift",
            "",
            "The USD reference passed SHA-256, schema, order and dtype checks. Both samples use float64 before log1p.",
            "",
            (
                f"PSI on log1p(amount) = **{result['amount_psi']:.4f}** using reference deciles "
                "(ties merged, probability floor 1e-6). "
                f"Evidently ValueDrift KS p-value = {result['amount_ks_p']:.5g}."
            ),
            "",
            "## Score drift - informational only",
            "",
            (
                f"Calibrated score KS D = {result['score_ks']:.4f}. `non_gating_while_hold: {str(result['non_gating_while_hold']).lower()}`. "
                "No threshold update or promotion. These distribution comparisons do not measure fraud accuracy. "
                "Delayed v1.1 labels use observed_label and label_observed_at in the sink."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


async def run(db, path: Path, source="Latest consumed window"):
    from backend.app.ml.serving import Registry

    bundle = ROOT / "ml/artifacts"
    registry = Registry(bundle / "runtime")
    meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
    if meta != registry.meta:
        raise ValueError("Repack serving metadata before monitoring")
    sink = ConsumedScoringEvent
    # No feature data on Kafka. A left join makes missing pre-0004 snapshots visible.
    async with db.session() as session:
        rows = (
            await session.execute(
                select(sink.payload, FraudPrediction.feature_vector)
                .outerjoin(FraudPrediction, FraudPrediction.transaction_id == sink.transaction_id)
                .order_by(sink.consumed_at.desc(), sink.event_id.desc())
                .limit(10000)
            )
        ).all()
    if not rows or any(vector is None or event["schema_hash"] != SCHEMA_HASH for event, vector in rows):
        raise ValueError("Expected consumed events with matching scoring-time snapshots")
    arm = meta["champion_family"] + "-" + registry.uris["champion"].split("#")[1][:16]
    if any(event["model_version"] != arm for event, _ in rows):
        raise ValueError("Window requires a matching single-model baseline")
    reference = load_reference(bundle)
    raw = (
        registry.sessions["champion"].run(None, {"features": reference.astype(np.float32)})[0][:, 1].astype(np.float64)
    )
    result = compare(
        meta,
        reference,
        np.asarray([v for _, v in rows], dtype=float),
        registry.calibrators["champion"].predict(raw),
        np.array([e["calibrated_prob"] for e, _ in rows]),
    )
    path.write_text(render(result, source), encoding="utf-8", newline="\n")
    return result


async def main():
    db = database()
    try:
        await run(db, ROOT / "docs/04-ml-reports/drift-report.md")
    finally:
        await db.dispose()


if __name__ == "__main__":
    asyncio.run(main())
