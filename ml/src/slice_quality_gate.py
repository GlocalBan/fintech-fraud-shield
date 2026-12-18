"""Offline dual-threshold checks, with explicit abstention for sparse populations."""

from collections import Counter

import numpy as np

from ml.src.causal_graph_mixup import Panel
from ml.src.contextual_ope import _usd, paired_interval
from ml.src.delayed_feedback import DAY
from ml.src.tail_dfl import BANDS, bins
from shared.decision_policy import SPEC

TARGETS = ("amount:>=500", "ProductCD:R", "P_emaildomain:focus.test")
UNKNOWN = "INSUFFICIENT_EVIDENCE"


def vocabulary(domains, products, k):
    counts = Counter(d for d in domains if d)
    return sorted(counts, key=lambda key: (-counts[key], key))[:k], sorted(set(products) - {""})


def slices(x, domains, products, states, names):
    top, known = names
    domain, product = np.asarray(domains), np.asarray(products)
    mail = np.where(domain == "", "MISSING", np.where(np.isin(domain, top), domain, "OTHER"))
    goods = np.where(np.isin(product, known), product, "UNKNOWN")
    history = np.where(x[:, 2] == 0, "cold-start", np.where(x[:, 2] <= 2, "sparse", "established"))
    families: dict[str, tuple[np.ndarray, tuple[str, ...]]] = {
        "amount": (np.asarray(BANDS)[bins(x[:, 0])], BANDS),
        "P_emaildomain": (mail, (*top, "OTHER", "MISSING")),
        "ProductCD": (goods, (*known, "UNKNOWN")),
        "history": (history, ("cold-start", "sparse", "established")),
        "graph": (np.asarray(states), ("missing-edge", "saturated", "normal")),
    }
    return {f"{family}:{key}": values == key for family, (values, levels) in families.items() for key in levels}


def check(panel, groups, scores, baseline, cfg, reps):
    spec = cfg["slices"]
    guard = SPEC["guardrails"]
    action, costs = _usd(panel.y, panel.x[:, 0], scores)
    ref = _usd(panel.y, panel.x[:, 0], baseline)[1]
    block = float(np.mean(action == "BLOCK"))
    review = float(np.mean(action == "REVIEW"))
    absolute: list[str] = []
    relative: list[str] = []
    if not guard["min_block_rate_holdout"] <= block <= guard["max_block_rate_holdout"]:
        absolute.append("BLOCK")
    if review > guard["max_review_rate_holdout"]:
        absolute.append("REVIEW")
    rows = {}
    days = panel.t // DAY
    idx = days - days.min()
    for key, mask in groups.items():
        n, hits = int(mask.sum()), int(panel.y[mask].sum())
        active = len(np.unique(idx[mask]))
        row: dict = {
            "n": n,
            "positives": hits,
            "days": active,
            "status": "EMPTY" if n == 0 else "NO_EVIDENCE",
            "bias": None,
            "delta": None,
            "ci": None,
            "margin_ci": None,
        }
        rows[key] = row
        if n < spec["min_rows"] or hits < spec["min_positives"] or active < spec["min_days"]:
            continue
        ratio = float(scores[mask].sum() / hits)
        if not guard["min_slice_calibration_bias_ratio"] <= ratio <= guard["max_slice_calibration_bias_ratio"]:
            absolute.append(key)
        # Empty days contribute zero dollars. Avoid dividing by zero baseline loss.
        daily = np.bincount(idx[mask], weights=costs[mask] - ref[mask], minlength=int(idx.max()) + 1)
        prior = np.bincount(idx[mask], weights=ref[mask], minlength=len(daily))
        ci = paired_interval(daily - spec["relative_cap"] * prior, reps, cfg["seed"])
        if ci[0] > 0:
            relative.append(key)
        status = "FALSIFIED" if key in absolute or key in relative else "PASS" if ci[1] <= 0 else UNKNOWN
        row.update(
            bias=ratio,
            status=status,
            delta=float(daily.sum()),
            ci=paired_interval(daily, reps, cfg["seed"]),
            margin_ci=ci,
        )
    non_empty = [r for r in rows.values() if r["status"] != "EMPTY"]
    verdict = "PASS" if non_empty and all(r["status"] == "PASS" for r in non_empty) else UNKNOWN
    return {
        "block": block,
        "review": review,
        "delta": float((costs - ref).sum()),
        "tier1": absolute,
        "tier2": relative,
        "slices": rows,
        "verdict": "FALSIFIED" if absolute or relative else verdict,
    }


def injection(target, cfg):
    """Trade two repaired error pairs for one new error pair inside a single target slice."""
    if target not in TARGETS:
        raise ValueError("Unknown stress case")
    i = np.arange(10000)
    j = i % 1000
    focus = j < 200
    x = np.zeros((len(i), 6))
    # Keep non-amount interventions inside one band. Shared errors in the
    # complement make the global gain small without diluting the target.
    x[:, 0] = np.where(focus, 500, 260) if target == TARGETS[0] else np.where(focus, 260, 120)
    domain = np.where(focus & (target == TARGETS[2]), "focus.test", "other.test")
    product = np.where(focus & (target == TARGETS[1]), "R", "W")
    names = vocabulary(["focus.test", "other.test"], ["R", "W"], cfg["slices"]["top_k"])
    groups = slices(x, domain, product, np.full(len(i), "normal"), names)
    y = (j % 50 == 0).astype(int)
    base = y.astype(float)
    shared = (j >= 300) & (j < 800) & (j % 50 < 2)
    base[shared] = 1 - base[shared]
    candidate = base.copy()
    repaired = np.isin(j, [200, 201, 250, 251])
    base[repaired] = 1 - base[repaired]
    candidate[j < 2] = 1 - candidate[j < 2]
    return Panel(i // 1000 * DAY, x, y), groups, base, candidate
