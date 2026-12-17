"""Label-delayed diagnostics. Synthetic guardrail thresholds do not authorize promotion."""

import hashlib
import math

import numpy as np
from scipy.stats import fisher_exact, ks_2samp  # type: ignore[import-untyped]

from ml.src.drift_monitor import amount_metrics
from shared.decision_policy import SPEC, validate_policy
from shared.feature_spec import ROOT, SCHEMA_HASH, load_feature_spec

POLICY_DIGEST = "d258fba195728b8505c0e89a10913b2b9f9910487b7a23454be6fe81bfa1616d"
ACTIONS = ("APPROVE", "REVIEW", "BLOCK")
SLICES = ("<50", "[50,100)", "[100,500)", ">=500")


def _distribution(left, right):
    # Reference bins plus both outer edges detect drift even for a constant input.
    edges = np.unique(np.quantile(left, np.linspace(0, 1, 11)))

    def frequencies(a):
        bins = np.bincount(np.searchsorted(edges, a), minlength=len(edges) + 1) / len(a)
        bins = np.maximum(bins, 1e-6)
        return bins / bins.sum()

    p, q = frequencies(left), frequencies(right)
    psi = float((p - q) @ np.log(p / q))
    ks = (
        float(ks_2samp(left, right, method="asymp").statistic)
        if min(len(left), len(right)) >= 4
        else float(ks_2samp(left, right, method="exact").statistic)
    )
    # Biased RBF MMD² on a deterministic distribution grid to bound memory.
    quantiles = np.linspace(0, 1, 128)
    a, b = (np.quantile(v, quantiles) for v in (left, right))
    scale = float(left.std()) or 1.0

    def kernel(x, y):
        return np.exp(-0.5 * ((x[:, None] - y) / scale) ** 2).mean()

    mmd = math.sqrt(max(0.0, float(kernel(a, a) + kernel(b, b) - 2 * kernel(a, b))))
    return {"psi": psi, "ks": ks, "mmd": mmd, "breached": psi >= 0.2 or ks >= 0.2 or mmd >= 0.2}


def _prepare(values):
    if values["schema_hash"] != SCHEMA_HASH:
        raise ValueError("Unexpected schema hash")
    x = np.asarray(values["features"], dtype=float)
    if x.ndim != 2 or not len(x) or x.shape[1] != 16 or not np.isfinite(x).all() or (x[:, 0] < 0).any():
        raise ValueError("Expected finite 16-column input")
    data = {"features": x}
    for key in (
        "scores",
        "shadow_scores",
        "p0",
        "p1",
        "decisions",
        "raw_decisions",
        "shadow_decisions",
        "labels",
        "case_source",
        "ot_age_days",
        "label_age_days",
        "efw",
        "three_ds",
    ):
        category = key in ("decisions", "raw_decisions", "shadow_decisions", "case_source")
        optional = key in ("labels", "efw", "three_ds", "ot_age_days", "label_age_days")
        a = np.asarray(
            values.get(key, np.full(len(x), np.nan)) if optional else values[key], dtype=str if category else float
        )
        if a.shape != (len(x),):
            raise ValueError(f"Unaligned {key}")
        if category:
            allowed = ("exploration", "policy", "unknown") if key == "case_source" else ACTIONS
            if not np.isin(a, allowed).all():
                raise ValueError(f"Invalid {key}")
        elif optional:
            observed = a[~np.isnan(a)]
            if (
                not np.isfinite(observed).all()
                or (observed < 0).any()
                or (not key.endswith("_days") and not np.isin(observed, [0, 1]).all())
            ):
                raise ValueError(f"Invalid observations for {key}")
        elif not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
            raise ValueError(f"Invalid probability in {key}")
        data[key] = a
    if (data["p0"] > data["p1"]).any() or (data["label_age_days"] > data["ot_age_days"]).any():
        raise ValueError("Inverted interval or pre-event label")
    explored = data["case_source"] == "exploration"
    if np.any(explored & ((x[:, 0] > 150) | (data["raw_decisions"] != "BLOCK") | (data["decisions"] != "REVIEW"))):
        raise ValueError("Invalid exploration cohort")
    return data


def _rate(x):
    return float(np.mean(x)) if len(x) else None


def _early(d, source):
    # Both ages use the same as-of instant. Their difference is the observation delay.
    return (d["case_source"] == source) & np.isfinite(d["labels"]) & ((d["ot_age_days"] - d["label_age_days"]) < 30)


def _fresh(ages):
    available = ages[np.isfinite(ages)]
    if not len(available):
        return {"status": "NO_EVIDENCE", "sufficiency": 0.0, "age_days": None}
    age = float(available.min())
    score = math.exp(-0.02 * age)
    return {"status": "FRESHNESS_BREACH" if score < 0.8 else "OK", "sufficiency": score, "age_days": age}


def _operational(a, b):
    result: dict[str, object] = {}
    for source in ("exploration", "policy"):
        old, new = (d["labels"][_early(d, source)] for d in (a, b))
        pvalue = None
        if len(old) and len(new):
            pvalue = float(fisher_exact([[v.sum(), len(v) - v.sum()] for v in (old, new)]).pvalue)
        result[source] = {"reference_rate": _rate(old), "rate": _rate(new), "n": len(new), "fisher_p": pvalue}
        # Bonferroni over the two source comparisons in this look.
        result[source + "_shift"] = pvalue is not None and pvalue < 0.025
    for key in ("efw", "three_ds"):
        result[key + "_rate"] = _rate(b[key][np.isfinite(b[key])])
    return result


def _disagreement(d):
    return {
        "rate": float(np.mean(d["raw_decisions"] != d["shadow_decisions"])),
        "mean_abs_diff": float(np.mean(np.abs(d["scores"] - d["shadow_scores"]))),
    }


def _slices(d):
    observed = np.isfinite(d["labels"])
    groups = np.digitize(d["features"][:, 0], [50, 100, 500])
    result = {}
    for i, name in enumerate(SLICES):
        use = observed & (groups == i)
        # A probability interval is not an individual label prediction set.
        # Measure signed distance of slice prevalence from the mean interval.
        residual = gap = None
        if use.any():
            prevalence = d["labels"][use].mean()
            residual = float(prevalence - d["scores"][use].mean())
            gap = float(prevalence - np.clip(prevalence, d["p0"][use].mean(), d["p1"][use].mean()))
        result[name] = {"n": int(use.sum()), "calibration_residual": residual, "coverage_residual": gap}
    return result


def evaluate_composite_7proxy_drift(reference, current):
    order = load_feature_spec().contract["x-model-feature-order"]
    validate_policy(SPEC)
    raw = (ROOT / "contracts/decision-policy.json").read_text(encoding="utf-8")
    if hashlib.sha256(raw.encode("utf-8")).hexdigest() != POLICY_DIGEST:
        raise ValueError("Decision policy drift")
    a, b = map(_prepare, (reference, current))
    columns = {k: _distribution(x, y) for k, x, y in zip(order, a["features"].T, b["features"].T, strict=True)}
    # Reuse the previous log-amount diagnostic on the same observations.
    amount_psi, amount_ks_p = amount_metrics(a["features"][:, 0], b["features"][:, 0])
    actions = {
        key: {action: float(np.mean(d["decisions"] == action)) for action in ACTIONS}
        for key, d in (("reference", a), ("current", b))
    }
    change = max(abs(actions["reference"][k] - actions["current"][k]) for k in ACTIONS)
    scores = _distribution(a["scores"], b["scores"])
    widths = _distribution(a["p1"] - a["p0"], b["p1"] - b["p0"])
    old, pair = map(_disagreement, (a, b))
    early = _early(b, "exploration")
    # Count mature evidence only once both label and settlement horizon are available.
    mature = np.isfinite(b["labels"]) & (b["ot_age_days"] >= 30)
    fresh = {
        "OT": _fresh(b["ot_age_days"][early]),
        "early_label": _fresh(b["label_age_days"][early]),
        "PSMT": _fresh(np.minimum(b["ot_age_days"][mature] - 30, b["label_age_days"][mature])),
    }
    return {
        "feature_drift": {
            "columns": columns,
            "amount_log_psi": amount_psi,
            "amount_ks_p": amount_ks_p,
            "breached": any(v["breached"] for v in columns.values()),
        },
        "score_action_shift": {"scores": scores, "actions": actions, "breached": scores["breached"] or change >= 0.1},
        "epistemic_uncertainty_and_coverage": {"width": widths, "slices": _slices(b), "reference_slices": _slices(a)},
        "cross_model_disagreement": {
            **pair,
            "reference": old,
            "breached": pair["rate"] - old["rate"] >= 0.1 or pair["mean_abs_diff"] - old["mean_abs_diff"] >= 0.05,
        },
        "operational_proxies": _operational(a, b),
        "freshness_sufficiency": fresh,
        "upstream_contract_and_blindspot_audit": {
            "schema_hash": SCHEMA_HASH,
            "policy_version": SPEC["policy_version"],
            "pure_concept_drift_blindspot_mitigated": fresh["OT"]["status"] == fresh["early_label"]["status"] == "OK",
            "scope": "Observed early exploration cohort only. No inference outside supported actions.",
        },
    }
