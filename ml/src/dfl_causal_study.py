"""Frozen offline study. Run python -m ml.src.dfl_causal_study --markdown."""

import argparse
import hashlib
import io
import json
import sys
from dataclasses import dataclass

import duckdb
import numpy as np
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]
from sklearn.tree import DecisionTreeClassifier  # type: ignore[import-untyped]

from ml.src import causal_graph_mixup as mix
from ml.src import delayed_feedback as df
from ml.src import slice_quality_gate as gate
from ml.src import streaming_entity_graph as graph
from ml.src import tail_dfl as tail
from ml.src.calibrate_and_policy import reliability
from ml.src.closed_loop_sim import table
from ml.src.contextual_ope import _usd, paired_interval
from scripts.ml_test_score_audit import audit
from shared.feature_spec import ROOT

CONFIG = ROOT / "ml/configs/dfl_causal_graph.yaml"
REPORT = ROOT / "docs/04-ml-reports/dfl-causal-graph-v3.3.md"
EVIDENCE = "L2_TEST_PROOF (Offline Research Evaluation)"


@dataclass
class Cohort:
    panel: mix.Panel
    domains: np.ndarray
    products: np.ndarray
    states: np.ndarray


def canary_frame(cfg):
    """The approved extension of the Wave 1A prefix. No gap labels enter the frame."""
    start = cfg["eval_days"][1] * df.DAY
    first, stop = (day * df.DAY for day in cfg["canary_days"])
    if (start, first, stop) != (137 * df.DAY, 140 * df.DAY, 152 * df.DAY) or stop >= df.START:
        raise ValueError("Unexpected canary bounds")
    data = df.verified_bytes(graph.SOURCE, graph.DIGEST)
    with duckdb.connect(config={"threads": 1}) as db:
        source = db.read_parquet(io.BytesIO(data))
        frame = (
            source.filter(f"tx_ts >= {start} AND tx_ts < {stop}")
            .project(
                f"tx_ts, card1, addr1, P_emaildomain, ProductCD, TransactionAmt, CASE WHEN tx_ts >= {first} THEN label END AS label"
            )
            .df()
        )
    if not frame.tx_ts.is_monotonic_increasing or frame.loc[frame.tx_ts < first, "label"].notna().any():
        raise ValueError("Invalid gap history")
    return frame


def _replay(frame, store):
    # Read queue lengths after expiry and before the pending peer group commits.
    x = np.empty((len(frame), len(graph.COLUMNS)))
    states = []
    for event in graph.development_messages(frame):
        x[event.uid] = store.process((event,))[0]
        saturated = any(
            len(store.nodes.get(key, ())) >= store.limit for key in (("card", event.card), ("email", event.email))
        )
        states.append("missing-edge" if not event.email else "saturated" if saturated else "normal")
    return x, np.asarray(states)


def _cohort(frame, replay, bounds):
    x, states = replay
    t = frame.tx_ts.to_numpy(dtype=np.int64)
    start, end = bounds
    mask = (t >= start * df.DAY) & (t < end * df.DAY)
    rows = frame.loc[mask]
    if not rows.label.isin([0, 1]).all():
        raise ValueError("Invalid labels in scored window")
    panel = mix.Panel(t[mask], x[mask], rows.label.to_numpy(dtype=np.int64))
    domains = rows.P_emaildomain.fillna("").str.strip().str.lower().to_numpy(dtype=str)
    return Cohort(panel, domains, rows.ProductCD.fillna("").to_numpy(dtype=str), states[mask])


def _fixture(panel, offset=0):
    n = len(panel.y)
    return Cohort(
        mix.Panel(panel.t + offset * df.DAY, panel.x, panel.y),
        np.full(n, "control.test"),
        np.full(n, "W"),
        np.full(n, "normal"),
    )


def _graph_model(train, cfg):
    discovery = mix.fit_environment_discovery(train.x, train.y, cfg)
    x, y = mix.apply_causal_mixup(train.x, train.y, discovery, cfg, np.random.default_rng(cfg["seed"]))
    spec = cfg["study"]
    return DecisionTreeClassifier(
        max_depth=spec["max_depth"],
        min_samples_leaf=spec["min_samples_leaf"],
        random_state=cfg["seed"],
        class_weight=None,
    ).fit(x, y)


def _direction(ci):
    if ci is None:
        return gate.UNKNOWN
    return "PASS" if ci[1] < 0 else "FALSIFIED" if ci[0] > 0 else gate.UNKNOWN


def _joint(outcomes):
    if "FALSIFIED" in outcomes:
        return "FALSIFIED"
    return "PASS" if all(v == "PASS" for v in outcomes) else gate.UNKNOWN


def _measure(cohort, models, graph_model, names, cfg, reps):
    panel = cohort.panel
    x, y, days = panel.x, panel.y, panel.t // df.DAY
    a = x[:, 0]
    groups = gate.slices(x, cohort.domains, cohort.products, cohort.states, names)
    preds = models.predict(x)
    preds[mix.MIXUP] = graph_model.predict_proba(x)[:, 1]
    base = preds[mix.BASELINE]
    actions, ref = _usd(y, a, base)
    arms = {}
    for name, scores in preds.items():
        act, cost = _usd(y, a, scores)
        mismatch = (a < 500) & ((scores.view(np.uint64) != base.view(np.uint64)) | (act != actions))
        if name in tail.DFL and mismatch.any():
            raise ValueError("Tail residual leaked into the body")
        delta = np.bincount(days - days.min(), weights=cost - ref)
        arms[name] = {
            "usd": float(cost.sum()),
            "delta": float(delta.sum()),
            "ci": paired_interval(delta, reps, cfg["seed"]),
            "pr_auc": float(average_precision_score(y, scores)),
            "ece": reliability(y, scores)[1],
            "body_mismatches": int(mismatch.sum()),
            "tail": tail.tail_metrics(panel, scores, base, cfg, reps),
            "gate": gate.check(panel, groups, scores, base, cfg, reps),
        }
    return {"n": len(y), "days": len(np.unique(days)), "body": int((a < 500).sum()), "arms": arms}


def _injections(cfg, reps):
    cases = {}
    caught = 0
    for key in gate.TARGETS:
        panel, groups, base, candidate = gate.injection(key, cfg)
        row = gate.check(panel, groups, candidate, base, cfg, reps)
        cases[key] = {"global_delta": row["delta"], "failed": row["tier2"], **row["slices"][key]}
        if row["delta"] < 0 and not row["tier1"] and row["tier2"] == [key] and row["verdict"] == "FALSIFIED":
            caught += 1
    return {"caught": caught, "cases": cases}


def _parity(cfg):
    """Analytic two-hop probe with a one-second lag, a simultaneous peer and a future event."""
    events = [graph.Message(i, t, str(i), "d", "e", 100.0) for i, t in enumerate([0, 1, 1, 2])]
    batched, _ = graph.replay(events, cfg)
    single, _ = graph.replay(events[:2], cfg, batch_size=1)
    expected = [v for w in cfg["graph"]["window_sec"] for v in (1, np.exp(-1 / w), 0.5, 1)]
    return {
        "max_error": float(abs(batched[1, graph.TWO_HOP] - expected).max()),
        "invariant": single.tobytes() == batched[:2].tobytes(),
        "device_id": "NOT_VERIFIED",
    }


def _verdicts(result):
    windows = [result[w]["arms"] for w in ("eval", "canary")]
    by_arm = {}
    for name in tail.DFL:
        by_arm[name] = _joint([_direction(arms[name]["tail"]["family_ci"]) for arms in windows])
    result["h11_by_arm"] = by_arm
    control = any(_direction(result["control"][key]["family_ci"]) == "PASS" for key in tail.DFL)
    h11 = (
        "PASS" if "PASS" in by_arm.values() else "FALSIFIED" if set(by_arm.values()) == {"FALSIFIED"} else gate.UNKNOWN
    )
    parity = result["parity"]
    syn = result["synthetic_graph"]
    h14 = []
    for arms in windows:
        r = arms[tail.IVAP]["tail"]
        h14.extend([_direction(r["bias_delta_ci"]), _direction(r["ni_ci"])])
    return {
        "H11": h11 if control else gate.UNKNOWN,
        "H12": "PASS" if parity["invariant"] and parity["max_error"] < 1e-12 else "FALSIFIED",
        "H13": _joint(
            [_direction(syn["arms"][mix.MIXUP]["worst"]["ci"]), _direction(syn["worst_mixup_vs_vanilla_ci"])]
        ),
        "H14": _joint(h14) if result["calibration"][-1] == "FITTED" else gate.UNKNOWN,
        "H15": "PASS" if result["injections"]["caught"] == len(gate.TARGETS) else "FALSIFIED",
    }


def run_study(fast=False):
    cfg = graph.config()
    reps = cfg["study"]["test_repetitions" if fast else "study_repetitions"]
    a, b, c = tail.control(cfg)
    scores = tail.fit(a, b, cfg, control=True).predict(c.x)
    control = {k: tail.tail_metrics(c, scores[k], scores[mix.BASELINE], cfg, reps) for k in (mix.BASELINE, *tail.DFL)}
    sim, scenarios = mix.synthetic_panels(cfg, per_day=60 if fast else None)
    result: dict = {
        "evidence": EVIDENCE,
        "profile": "synthetic smoke" if fast else "development",
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "development_sha256": None if fast else graph.DIGEST,
        "config": cfg,
        "reps": reps,
        "control": control,
        "injections": _injections(cfg, reps),
        "parity": _parity(cfg),
        "synthetic_graph": mix.compare(sim, scenarios, cfg, reps),
    }
    store = graph.RawMessageStore(cfg)
    if fast:
        train, cal, evaluation = _fixture(a), _fixture(b), _fixture(c)
    else:
        frame = graph.load_development_graph_frame(cfg)
        replay = _replay(frame, store)
        train = _cohort(frame, replay, cfg["train_days"])
        cal = _cohort(frame, replay, cfg["calibration_days"])
        evaluation = _cohort(frame, replay, cfg["eval_days"])
        result["prefix"] = {
            **store.stats,
            "last_source_ts": frame.attrs["last_ts"],
            "email_events": int((replay[0][:, -1] == 0).sum()),
            "with_week_neighbors": int((replay[0][:, graph.TWO_HOP.start + 4] > 0).sum()),
        }
    models = tail.fit(train.panel, cal.panel, cfg)
    graph_model = _graph_model(train.panel, cfg)
    names = gate.vocabulary(train.domains, train.products, cfg["slices"]["top_k"])
    result["fit_rows"] = [len(train.panel.y), len(cal.panel.y)]
    result["calibration"] = models.calibration.status
    result["email_graph"] = mix.compare(train.panel, {"development": evaluation.panel}, cfg, reps)
    result["eval"] = _measure(evaluation, models, graph_model, names, cfg, reps)
    # No fitting, threshold selection or changes to vocabularies beyond this point.
    if fast:
        canary = _fixture(mix.Panel(c.t[:6000], c.x[:6000], c.y[:6000]), 18)
    else:
        extension = canary_frame(cfg)
        canary = _cohort(extension, _replay(extension, store), cfg["canary_days"])
    store.finish()
    result["canary"] = _measure(canary, models, graph_model, names, cfg, reps)
    result["verdicts"] = _verdicts(result)
    evidence = audit()
    result["governance"] = {
        item["id"]: item["score"] for item in evidence["tests"] if item["id"] in ("Model 2", "Model 4", "Model 6")
    }
    result["governance"]["Overall"] = evidence["overall_score"]
    result["governance"]["NOT_VERIFIED"] = list(evidence["production_observation_gap"].values()).count("NOT_VERIFIED")
    result["torch_imported"] = "torch" in sys.modules
    if result["torch_imported"]:
        raise RuntimeError("CPU-only study required")
    return result


def _ci(bounds):
    if bounds is None:
        return None
    return f"[{bounds[0]:.6g}, {bounds[1]:.6g}]"


def _graph_table(experiment):
    return table(
        [
            {
                "Arm": arm,
                "Environment": name,
                "USD": row["usd"],
                "Delta": row["delta"],
                "95% CI": _ci(row["ci"]),
                "PR-AUC": row.get("pr_auc"),
                "ECE": row.get("ece"),
            }
            for arm, envs in experiment["arms"].items()
            for name, row in envs.items()
        ]
    )


def _window(result, name):
    period = result[name]
    rows = period["arms"]
    full, tails, tests, gates, details = [], [], [], [], []
    for arm, data in rows.items():
        full.append(
            {
                "Arm": arm,
                "USD": data["usd"],
                "Delta": data["delta"],
                "95% CI": _ci(data["ci"]),
                "PR-AUC": data["pr_auc"],
                "ECE": data["ece"],
                "Body changes": data["body_mismatches"],
            }
        )
        r = data["tail"]
        tails.append(
            {
                "Arm": arm,
                "Tail USD": r["usd"],
                "Delta": r["delta"],
                "95% CI": _ci(r["ci"]),
                "Bias ratio": r["bias_ratio"],
                "Absolute bias": r["abs_bias"],
                "ECE": r["ece"],
                "PR-AUC": r["pr_auc"],
                "Recall at 0.10": r["high_risk_recall"],
            }
        )
        if arm in tail.DFL or arm == tail.IVAP:
            tests.append(
                {
                    "Arm": arm,
                    "DFL adjusted CI": _ci(r["family_ci"]) if arm in tail.DFL else "-",
                    "Absolute bias delta CI": _ci(r["bias_delta_ci"]),
                    "NI margin CI (USD)": _ci(r["ni_ci"]),
                }
            )
        g = data["gate"]
        gates.append(
            {
                "Arm": arm,
                "BLOCK": g["block"],
                "REVIEW": g["review"],
                "Tier 1 violations": ", ".join(g["tier1"]) or "-",
                "Tier 2 violations": ", ".join(g["tier2"]) or "-",
                "Empty": sum(s["status"] == "EMPTY" for s in g["slices"].values()),
                "Unsupported": sum(s["status"] == "NO_EVIDENCE" for s in g["slices"].values()),
                "Gate": g["verdict"],
            }
        )
        for key, s in g["slices"].items():
            details.append(
                {
                    "Arm": arm,
                    "Slice": key,
                    "Rows": s["n"],
                    "Fraud": s["positives"],
                    "Days": s["days"],
                    "Bias": s["bias"],
                    "Delta": s["delta"],
                    "95% CI": _ci(s["ci"]),
                    "Margin CI": _ci(s["margin_ci"]),
                    "Slice verdict": s["status"],
                }
            )
    base = rows[mix.BASELINE]["tail"]
    lo, hi = result["config"][name + "_days"]
    return f"""## {name.capitalize()} [{lo},{hi})

{period["n"]} transactions across {period["days"]} days. Body changes count unequal score bits or actions on {period["body"]} transactions below USD 500.

{table(full)}

### Tail and calibration

{base["n"]} transactions of at least USD 500, including {base["positives"]} frauds.

{table(tails)}

{table(tests)}

### Dual-threshold gate

{table(gates)}

<details>
<summary>All slice contrasts, including unsupported levels</summary>

{table(details)}

</details>"""


def render(result):
    cfg = result["config"]
    thresholds = cfg["slices"]
    syn = result["synthetic_graph"]
    control = table(
        [
            {"Arm": name, "Tail USD": r["usd"], "Delta": r["delta"], "95% CI": _ci(r["ci"])}
            for name, r in result["control"].items()
        ]
    )
    proof = table(
        [
            {
                "Target": key,
                "Global delta": r["global_delta"],
                "Slice delta": r["delta"],
                "95% CI": _ci(r["ci"]),
                "Rejected": ", ".join(r["failed"]),
            }
            for key, r in result["injections"]["cases"].items()
        ]
    )
    outcomes = table([{"Hypothesis": k, "Verdict": v} for k, v in result["verdicts"].items()])
    return f"""# Decision-focused learning and causal graph stress tests v3.3

**{EVIDENCE}** · {result["profile"]} · CPU only

{outcomes}

## Locked design

Train [0,42) and calibration [75,89) contain {result["fit_rows"][0]} and {result["fit_rows"][1]} rows. The label maturity delay is 30 days with a three-day embargo. Empty calendar days supply no training rows. The label-free graph consumes earlier messages only, including [137,140). All five arms, slice vocabularies and thresholds freeze before the single canary scoring pass per run. The second run checks reproducibility. No model selection or promotion uses canary outcomes.

Deltas subtract the same-window PFL cost. Negative favors the candidate. Policy v1.1 charges realized USD with BLOCK before REVIEW before APPROVE on ties. The oracle costs zero for either realized class. Intervals use {result["reps"]} paired calendar-day bootstrap draws with replacement, seed {cfg["seed"]}, and 95% percentile bounds unless specified. PR-AUC uses average precision. ECE uses 15 equal-width bins. Bias is summed risk divided by fraud count. Absolute bias is the distance from one. These short windows cannot establish long-run production quality.

### H11 · Tail-local decisions

The unweighted LightGBM backbone uses six one-hop columns, {cfg["tail"]["estimators"]} trees and one CPU thread. The backbone fits on [0,42). Both residuals fit out-of-sample predictions on calibration [75,89) rows of at least USD 500. SPO+ (Elmachtoub and Grigas, 2022) retains the best L2-regularized iterate over 256 projected subgradient steps on the unit ball, with step size 1e-4 / sqrt(t + 1). Training and inference clip scores to [0,1]. The tree maximizes realized regret reduction over fixed offsets, with depth {cfg["tail"]["max_depth"]}, at least {cfg["tail"]["min_samples_leaf"]} rows and {cfg["tail"]["min_positives_leaf"]} frauds per child. Body scores and actions must be bit-identical.

Under Policy v1.1, REVIEW hedges uncertainty but never minimizes realized cost for either binary outcome. Skewed Bernoulli tails violate the central symmetry assumption behind the SPO+ Fisher consistency guarantee. Even a correct subgradient solver can favor APPROVE over a cheaper hedge in expectation.

H11 requires a positive control and the same arm to lower tail USD in both windows. Two-sided 97.5% Bonferroni intervals apply the first Holm-Bonferroni threshold to both arms conservatively, without step-down. Each arm passes with both upper bounds below zero and fails with any lower bound above zero. H11 is falsified if both arms fail. Overlap otherwise leaves insufficient evidence. Arm results: {result["h11_by_arm"]}.

The synthetic amount-only backbone can fit the 2% body rate but pools two USD 600 strata with 4% and 60% fraud. Only the residuals can distinguish them. Repeated identical day compositions explain point intervals.

{control}

### H12 · Event-time parity

The analytic one-second probe requires error below 1e-12 and byte invariance to batching, peers and future events. This is a deterministic check with no sampling interval. The independent brute-force oracle is in tests/test_streaming_entity_graph.py. Real device_id links remain NOT_VERIFIED. Only email links support the real two-hop replay.

Probe: {result["parity"]}. Prefix counters before committing the final pending peer group: {result.get("prefix", "synthetic only")}.

### H13 · Worst-environment robustness

Wave 1A uses shallow trees throughout this section, including its one-hop PFL. Each bootstrap draw recomputes each arm's worst environment. H13 requires strictly lower synthetic worst-case USD against both one-hop and vanilla. A positive lower bound against either falsifies it. The mixup-minus-vanilla interval is {_ci(syn["worst_mixup_vs_vanilla_ci"])} USD. Environment proxies do not establish causal identification. Ranking and calibration metrics refer to individual environments only.

{_graph_table(syn)}

Email-only ablation on evaluation days, using the same Wave 1A trees. The five-arm window tables below use LightGBM as PFL.

{_graph_table(result["email_graph"])}

### H14 · Mondrian IVAP

Validation-only IVAP uses p = upper / (1 + upper - lower). Groups require both labels and {cfg["tail"]["min_calibration_positives"]} positives, otherwise they retain PFL with INSUFFICIENT_EVIDENCE. Status by USD band: {dict(zip(tail.BANDS, result["calibration"], strict=True))}.

Both windows must improve absolute tail bias and keep the upper bound on candidate minus {1 + cfg["tail"]["ni_margin"]:.2f} times PFL tail USD below zero. A positive lower bound on either contrast falsifies H14. Unresolved contrasts or an unsupported tail abstain. Decision residuals are evaluated as scores, with no calibration guarantee.

### H15 · Detect hidden regressions

Tier 1 enforces overall BLOCK in [0.0001, 0.05], REVIEW at most 0.20 and supported slice bias in [0.5, 2]. Tier 2 bounds candidate minus {1 + thresholds["relative_cap"]:.2f} times PFL slice USD. A positive lower bound rejects, an upper bound at most zero clears the margin. Crossing intervals abstain. These pointwise intervals screen slices without a simultaneous coverage claim. Any violation rejects the candidate. EMPTY slices have zero exposure and are excluded from clearance. At least one active slice is required. Sparse active slices return NO_EVIDENCE and prevent clearance, as do unresolved contrasts.

The six-feature pfl_1hop research backbone intentionally excludes ProductCD, and its Tier 1 bias failures on ProductCD:H/R/S in evaluation illustrate sensitivity to missing segment features.

Support requires {thresholds["min_rows"]} rows, {thresholds["min_positives"]} positives and {thresholds["min_days"]} active days. The top {thresholds["top_k"]} domains and known products come from training. History uses zero, one to two, or at least three prior weekly card events. Graph state prioritizes an unavailable email edge, then a full card or email queue, then normal.

H15 tests the detector. Each intervention repairs two error pairs outside a target and creates one inside it. All three must lower global loss and trigger exactly the targeted relative violation with no absolute violation. Detected {result["injections"]["caught"]}/3. Individual model clearance is reported separately.

{proof}

{_window(result, "eval")}

{_window(result, "canary")}

## Provenance and limits

- ml/data/processed/v20/development.parquet SHA-256: {result["development_sha256"]}
- ml/configs/dfl_causal_graph.yaml SHA-256: {result["config_sha256"]}
- Reproduce with `uv run --frozen --all-groups python -m ml.src.dfl_causal_study --markdown`.
- ML Test Score: {result["governance"]}. All five production observations remain NOT_VERIFIED.
- torch_imported = {str(result["torch_imported"]).lower()}. No holdout or raw CSV input. No online latency, device coverage or production uplift claim.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    result = run_study()
    payload = json.dumps(result, allow_nan=False, sort_keys=True)
    if args.markdown:
        REPORT.write_text(render(result), encoding="utf-8", newline="\n")
    print(payload)


if __name__ == "__main__":
    main()
