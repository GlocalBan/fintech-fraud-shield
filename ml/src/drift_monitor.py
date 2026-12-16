"""Read-only, bounded HOLD monitoring of consumed scores and local scoring-time features."""

import asyncio
import itertools
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp  # type: ignore[import-untyped]
from sqlalchemy import select

from backend.app.db.models import ConsumedScoringEvent, FraudPrediction
from backend.app.workers import database
from ml.src.reference import load_reference
from shared.feature_spec import ROOT, SCHEMA_HASH, load_feature_spec


def chronological_windows(times):
    ts = np.asarray(times, dtype=np.float64)
    if ts.ndim != 1 or not ts.size or not np.isfinite(ts).all() or np.any(np.diff(ts) < 0):
        raise ValueError("Ordered event times required")
    cuts = np.linspace(ts[0], ts[-1] + 1, 5)[1:-1]
    windows = np.split(np.arange(len(ts)), np.searchsorted(ts, cuts))
    if any(not len(w) for w in windows):
        raise ValueError("Empty drift window")
    return windows


def amount_metrics(reference, current):
    """PSI and two-sided KS p-value on the same float64 log-amount samples."""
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

    return psi, float(ks_2samp(ref, cur).pvalue)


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
        f"{source} - {result['current_rows']} consumed events vs {result['reference_rows']} IEEE-CIS Validation rows.",
        f"Champion baseline - schema_hash `{SCHEMA_HASH}` - SciPy {version('scipy')}.",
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
                f"Two-sided KS p-value = {result['amount_ks_p']:.5g}."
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
    if "calibration" in result:
        leg = result["calibration"]
        lines.extend(
            [
                "",
                "## Realized calibration",
                "",
                f"Observed authorized rows {leg['n']}, ECE {leg['ece']:.6f}, bias >= USD 500 {leg['bias']}, alert {leg['alert']}."
                if leg
                else "No observed authorized settlements available.",
            ]
        )
    return "\n".join(lines) + "\n"


def calibration_leg(y, p, amount):
    """Realized calibration on a fully observed cohort. Empty high slices are inconclusive."""
    from ml.src.calibrate_and_policy import reliability
    from shared.decision_policy import evaluate_batch

    y, p, a = (np.asarray(x, dtype=float) for x in (y, p, amount))
    if (
        y.ndim != 1
        or not y.size
        or y.shape != p.shape
        or y.shape != a.shape
        or not np.isin(y, [0, 1]).all()
        or not np.all((p >= 0) & (p <= 1))
        or not np.isfinite(a).all()
        or (a < 0).any()
    ):
        raise ValueError("Invalid labeled window")
    high = a >= 500
    frauds = int(y[high].sum())
    bias = float(p[high].sum() / frauds) if frauds else None
    actions = evaluate_batch(p, a)[0]
    outcomes = evaluate_batch(y, a)[1]
    loss = np.choose(np.select([actions == "BLOCK", actions == "REVIEW"], [2, 1], default=0), outcomes.T)
    return {
        "n": len(y),
        "high_n": int(high.sum()),
        "high_fraud": frauds,
        "ece": reliability(y, p)[1],
        "bias": bias,
        "alert": None if bias is None else not 0.85 <= bias <= 1.15,
        "loss": float(loss.sum()),
    }


def response_study(times, labels, scores, amounts, matured_at):
    """Offline only. No value or label from a target window selects or fits its intervention."""
    from dataclasses import asdict

    from ml.src.evaluate_v2_2 import smooth

    t, y, p, a, ready = (np.asarray(v) for v in (times, labels, scores, amounts, matured_at))
    windows = chronological_windows(t)
    if any(v.shape != t.shape for v in (y, p, a, ready)) or (ready < t).any() or not np.isfinite(ready).all():
        raise ValueError("Invalid settlement clock")
    rows = []
    for i, (source, target) in enumerate(itertools.pairwise(windows), 1):
        fit = source[ready[source] < t[target[0]]]
        if not fit.size or not calibration_leg(y[fit], p[fit], a[fit])["alert"]:
            continue
        curve = smooth(p[fit], y[fit], a[fit], split="matured")
        corrected = curve.predict(p[target], a[target])
        rows.append(
            {
                "source": i,
                "target": i + 1,
                "fit_n": len(fit),
                "fit_end": int(t[fit[-1]]),
                "available_by": int(ready[fit].max()),
                "test_start": int(t[target[0]]),
                "curve": asdict(curve),
                "static": calibration_leg(y[target], p[target], a[target]),
                "response": calibration_leg(y[target], corrected, a[target]),
            }
        )
    return rows


def active_reference():
    from backend.app.core.config import Settings
    from backend.app.ml.serving import load_registry
    from ml.src.evaluate_v2_0 import windows
    from ml.src.evaluate_v2_2 import D

    pair = load_registry(Settings().model_artifacts_dir)
    model = pair.members["champion"]
    x, _, _, t, _, _, _, late = windows(D)
    ref = x[late]
    meta = pair.members["challenger"].meta if len(model.order) == 12 else model.meta
    return pair, meta, ref, model.primary_scores(model.adapter.project(ref)), int(t[late[-1]])


def replay_v22():
    from ml.src.evaluate_v2_2 import GAP, LOCK, RECEIPT, REPLAY, RESULT, WORK, digest, prior

    evidence = json.loads(RESULT.read_text(encoding="utf-8"))
    if (
        digest(LOCK) != evidence["lock_sha256"]
        or digest(REPLAY) != evidence["replay_sha256"]
        or RECEIPT.read_text(encoding="utf-8") != digest(LOCK)
    ):
        raise ValueError("Invalid sealed predictions")
    pair, meta, ref, ref_scores, end = active_reference()
    active = "v22" if evidence["promotion_status"] == "PROMOTED" else "v12"
    if not pair.meta["champion_family"].startswith("v" + active[1] + "." + active[2] + ".0-"):
        raise ValueError("Serving role mismatch")
    current = load_reference(prior.BUNDLE)
    with np.load(REPLAY, allow_pickle=False) as data:
        t, y, p, a = (data[k] for k in ("time", "label", active, "amount"))
    if end + GAP >= t[0] or len(t) != 88581 or not np.array_equal(a.astype(np.float32), current[:, 0]):
        raise ValueError("Misaligned reference")
    identity = amount_metrics(current[:, 0].astype(np.float32), current[:, 0])
    if identity != (0.0, 1.0):
        raise ValueError("Float32/float64 amount identity failed")
    print(f"Amount identity n={len(current)} PSI={identity[0]} KS p={identity[1]}", flush=True)
    rows = []
    for i, w in enumerate(chronological_windows(t), 1):
        signals = compare(meta, ref, current[w], ref_scores, p[w])
        leg = calibration_leg(y[w], p[w], a[w])
        print("W", i, leg, flush=True)
        rows.append({"window": i, "calibration": leg, "distribution": signals})
    # IEEE-CIS exposes final labels but no observation times. Simulate availability
    # at each source window close and show the operational 30-day counterfactual separately.
    closes = np.empty_like(t)
    for w in chronological_windows(t):
        closes[w] = t[w[-1]]
    fast = response_study(t, y, p, a, closes)
    delayed = response_study(t, y, p, a, t + 30 * 86400)
    prior.base.save_json(
        WORK / "drift.json",
        {"active": active, "reference_n": len(ref), "windows": rows, "window_close": fast, "psmt_30d": delayed},
    )
    print("Independent window-close simulation", fast, "PSMT 30d", delayed, flush=True)


async def run(db, path: Path, source="Latest consumed window"):
    from datetime import UTC, datetime

    pair, meta, reference, reference_scores, _ = active_reference()
    now = datetime.now(UTC)
    sink = ConsumedScoringEvent
    # No feature data on Kafka. A left join makes missing pre-0004 snapshots visible.
    async with db.session() as session:
        rows = (
            await session.execute(
                select(
                    sink.payload,
                    FraudPrediction.feature_vector,
                    sink.observed_label,
                    sink.label_observed_at,
                    FraudPrediction.decision,
                )
                .outerjoin(FraudPrediction, FraudPrediction.transaction_id == sink.transaction_id)
                .order_by(sink.consumed_at.desc(), sink.event_id.desc())
                .limit(10000)
            )
        ).all()
    if not rows or any(vector is None or event["schema_hash"] != SCHEMA_HASH for event, vector, *_ in rows):
        raise ValueError("Expected consumed events with matching scoring-time snapshots")
    arm = pair.meta["champion_family"] + "-" + pair.uris["champion"].split("#")[1][:16]
    if any(event["model_version"] != arm for event, *_ in rows):
        raise ValueError("Window requires a matching single-model baseline")
    result = compare(
        meta,
        reference,
        np.asarray([r[1] for r in rows], dtype=float),
        reference_scores,
        np.array([r[0]["calibrated_prob"] for r in rows]),
    )
    settled = [r for r in rows if r[4] != "BLOCK" and r[2] is not None and r[3] is not None and r[3] <= now]
    result["calibration"] = (
        calibration_leg([r[2] for r in settled], [r[0]["calibrated_prob"] for r in settled], [r[1][0] for r in settled])
        if settled
        else None
    )
    path.write_text(render(result, source), encoding="utf-8", newline="\n")
    return result


def replay():
    """Compare elapsed-time windows to a fixed, earlier validation reference."""
    from backend.app.ml.serving import Registry
    from ml.src.evaluate_v2_0 import BUNDLE, LOCK, REPLAY, RESULT, base, digest

    evidence = json.loads(RESULT.read_text(encoding="utf-8"))
    registry = Registry(BUNDLE / "runtime")
    replay_path = REPLAY
    if digest(LOCK) != evidence["lock_sha256"] or digest(replay_path) != evidence["replay_sha256"]:
        raise ValueError("Replay checksum mismatch")
    if evidence["lock_sha256"] != registry.meta["release_v20"]["lock_sha256"] or registry.ensemble is None:
        raise ValueError("Mismatched primary model")
    current = load_reference(BUNDLE)
    with np.load(replay_path, allow_pickle=False) as cached:
        ts, prob = cached["time"], cached["prob"]
    if len(ts) != len(current) or len(prob) != len(ts):
        raise ValueError("Unaligned replay")
    from ml.src.graph_data import development

    x, _, _, time, _, val, _ = development("ieee-cis")
    ref_idx = val[time[val] >= time[val[len(val) // 2]]]
    if time[ref_idx].max() + base.CONFIG["embargo_sec"]["ieee-cis"] > ts.min():
        raise ValueError("Replay overlaps reference")
    ref = x[ref_idx]
    scores = registry.primary_scores(ref)
    identity = amount_metrics(current[:, 0].astype(np.float32), current[:, 0])
    if identity != (0.0, 1.0):
        raise ValueError("Identity check failed")
    window_results = []
    for i, indices in enumerate(chronological_windows(ts), 1):
        result = compare(registry.meta, ref, current[indices], scores, prob[indices])
        result.update(window=i, start=int(ts[indices[0]]), end=int(ts[indices[-1]]))
        window_results.append(result)
    base.save_json(base.DATA / "drift_v20.json", window_results)
    lines = [
        "# IEEE-CIS chronological replay · Release v2.0",
        "",
        f"Primary **{registry.meta['release_v20']['primary']}** · policy_version `1.1` · {registry.meta['promotion_status']} · non_gating_while_hold = {window_results[0]['non_gating_while_hold']}.",
        "",
        f"All {len(ts):,} held-out events, in four equal elapsed-time intervals. Tied timestamps stay together. Observed first and last seconds are shown. The fixed reference is the later Validation subwindow ({len(ref):,} rows). The gap before Holdout is {int(ts.min() - time[ref_idx].max()):,} s.",
        "",
        "The replay uses cached scores from the locked pass and manifest-verified USD feature vectors. Reference scores use the corresponding serving bundle. This is offline distribution monitoring. The internal live-stream test uses a separate report.",
        "",
        f"Frozen 16-column schema `{SCHEMA_HASH}`. Float32 vs float64 amount identity on the full reference file gave PSI = {identity[0]:.1f}, KS p = {identity[1]:.1f}.",
        "",
        "| Window | Event seconds | Rows | Schema | Max missing delta (pp) | Max velocity KS | Max zero-rate delta (pp) | log1p(amount) PSI | Amount KS p | Score KS |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in window_results:
        miss = max(map(abs, r["missing_delta"].values()))
        cold = max(map(abs, r["cold_start_delta"].values()))
        ks = max(r["velocity_ks"].values())
        lines.append(
            f"| W{r['window']} | {r['start']}..{r['end']} | {r['current_rows']:,} | PASS | {100 * miss:.4f} | {ks:.6f} | {100 * cold:.4f} | {r['amount_psi']:.6f} | {r['amount_ks_p']:.4g} | {r['score_ks']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Missingness includes imputation sentinels. Maxima are absolute. Zero velocity includes legitimate cold starts. Amount PSI uses fixed log1p reference deciles with ties merged and a 1e-6 probability floor. KS is the two-sample statistic except for the two-sided amount p-value. Score KS is informational and cannot establish fraud accuracy.",
            "",
            "## Per-feature trajectory",
            "",
            "Deltas are current minus reference in percentage points. Each velocity cell shows KS / zero-rate delta.",
            "",
            "| Feature | W1 | W2 | W3 | W4 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key in registry.order:
        values = []
        for r in window_results:
            if key in r["velocity_ks"]:
                values.append(f"{r['velocity_ks'][key]:.5f} / {100 * r['cold_start_delta'][key]:+.3f}")
            else:
                values.append(f"{100 * r['missing_delta'][key]:+.3f}")
        lines.append(f"| {key} | " + " | ".join(values) + " |")
    (base.DATA / "drift_v20.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines[:15]))


async def main():
    db = database()
    try:
        await run(db, ROOT / "docs/04-ml-reports/live-drift-report.md")
    finally:
        await db.dispose()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--v22", action="store_true")
    args = parser.parse_args()
    if args.v22:
        replay_v22()
    elif args.replay:
        replay()
    else:
        asyncio.run(main())
