"""Selective outcomes and simultaneous monitoring of fixed shadow comparisons."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import expit  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

from ml.src.counterfactual_ope import doubly_robust_expected_loss
from ml.src.shadow_msprt import MSPRT


@dataclass(frozen=True)
class Panel:
    x: np.ndarray
    z: np.ndarray
    high: np.ndarray
    accepted: np.ndarray
    y: np.ndarray


def investigator_panel(seed, n, beta, *, stochastic: bool = False):
    """Random assignment. The private signal affects selection and latent failure."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    z = rng.normal(size=n)
    high = rng.random(n) < 0.5
    risk = 0.9 * x[:, 0] - 0.55 * x[:, 1]
    draw = rng.random(n)
    threshold = np.where(high, 2.4, -0.6)
    accepted = draw < expit(threshold - risk - beta * z) if stochastic else risk + beta * z < threshold
    y = rng.binomial(1, expit(-1 + risk + beta * z))
    return Panel(x, z, high, accepted, y)


def contraction_evaluate(scores, observed, acceptance_rate):
    """Contract observed acceptances only. Failures use all assigned cases as denominator."""
    score, y = np.asarray(scores, float), np.asarray(observed, float)
    if (
        score.ndim != 1
        or y.shape != score.shape
        or not score.size
        or not np.isfinite(score).all()
        or not 0 <= acceptance_rate <= 1
    ):
        raise ValueError("Invalid contraction inputs")
    visible = np.flatnonzero(~np.isnan(y))
    k = round(len(y) * acceptance_rate)
    if k > len(visible) or not np.isin(y[visible], [0, 1]).all():
        raise ValueError("Insufficient accepted cases or invalid labels")
    keep = visible[np.argsort(score[visible], kind="stable")[:k]]
    return float(y[keep].sum() / len(y))


def contraction_study(seed, n=40000, *, stochastic=False):
    """Average absolute error over five points on a fixed X-only oracle evaluation curve."""
    rows = []
    for beta in (0.0, 0.5, 1.0, 2.0):
        panel = investigator_panel(seed, n, beta, stochastic=stochastic)
        train = np.arange(n) < n // 2
        visible = train & panel.accepted
        # All three nuisance fits and rankings use X only.
        eval_ids = (~train) & panel.high
        x = panel.x[eval_ids]
        scores = LogisticRegression().fit(panel.x[visible], panel.y[visible]).predict_proba(x)[:, 1]
        pilot = train & panel.high
        acceptance = LogisticRegression().fit(panel.x[pilot], panel.accepted[pilot]).predict_proba(x)[:, 1]
        accepted = panel.accepted[eval_ids]
        observed = np.where(accepted, panel.y[eval_ids], np.nan)
        high = float(accepted.mean())
        low = float(panel.accepted[(~train) & (~panel.high)].mean())
        if not 0 < low < high:
            raise ValueError("Investigator ordering violated")
        order = np.argsort(scores, kind="stable")
        curve = []
        for rate in np.linspace(low, high, 5):
            choose = np.zeros(len(x), dtype=bool)
            choose[order[: round(rate * len(x))]] = True
            contracted = contraction_evaluate(scores, observed, rate)
            imputed = np.where(accepted, observed, scores)
            naive = float(np.mean(choose * imputed))
            # Encoding denial as BLOCK gives zero realized failure by definition.
            # Both nuisance models are blind to the investigator-only signal.
            dr = doubly_robust_expected_loss(
                np.where(accepted, observed, 0.0),
                np.where(accepted, "APPROVE", "BLOCK"),
                np.where(choose, "APPROVE", "BLOCK"),
                np.where(accepted, acceptance, 1 - acceptance),
                scores * accepted,
                scores * choose,
            )
            oracle = float(np.mean(choose * panel.y[eval_ids]))
            curve.append([oracle, contracted, naive, dr["expected_loss"]])
        values = np.asarray(curve)
        mae = np.abs(values[:, 1:] - values[:, :1]).mean(axis=0)
        rows.append(
            {
                "beta": beta,
                "high": high,
                "low": low,
                "contraction": float(mae[0]),
                "imputation": float(mae[1]),
                "blind_dr": float(mae[2]),
            }
        )
    return rows


@dataclass(frozen=True, slots=True)
class Decision:
    raw_decision: str
    decision: str


def adjust(p_values, method):
    """Step-up adjusted running p-values in original hypothesis order."""
    p = np.asarray(p_values, float)
    if p.ndim != 1 or not len(p) or not np.all((p >= 0) & (p <= 1)) or method not in ("BH", "BY"):
        raise ValueError("Invalid family or adjustment")
    order = np.argsort(p)
    rank = np.arange(1, len(p) + 1)
    scale = (1 / rank).sum() if method == "BY" else 1.0
    sorted_q = p[order] * len(p) * scale / rank
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.minimum.accumulate(sorted_q[::-1])[::-1])
    return result


class SequentialFamily:
    """One fixed family. Keep evidence on the log scale at every observation."""

    def __init__(self, size: int):
        if size <= 0:
            raise ValueError("Empty family")
        self.tests = [MSPRT() for _ in range(size)]
        self.log_lr = np.zeros(size)
        self.p_star = np.ones(size)

    def update(self, index, active: Decision, shadow: Decision, label, amount):
        test = self.tests[index]
        test.update(active.raw_decision, shadow.raw_decision, label, amount)
        # Reuse the exact mixture kernel without inverting a confidence bound at each look.
        log_lr = test._log_ratio(test.total)
        if not math.isfinite(log_lr):
            raise ValueError("Non-finite likelihood ratio")
        self.log_lr[index] = log_lr
        self.p_star[index] = min(self.p_star[index], math.exp(-max(log_lr, 0.0)))

    def q_values(self, method):
        return adjust(self.p_star, method)


def first_fdp(path, nulls, method):
    """Find the first step-up crossing for this method, using only its prefix."""
    size = path.shape[1]
    ranks = np.arange(1, size + 1)
    scale = (1 / ranks).sum() if method == "BY" else 1.0
    crossed = np.any(np.sort(path, axis=1) * size * scale / ranks <= 0.05, axis=1)
    if not crossed.any():
        return 0.0
    reject = adjust(path[np.argmax(crossed)], method) <= 0.05
    return float(reject[:nulls].sum() / reject.sum())


def fdr_study(seed, repetitions):
    """Paired $25 APPROVE vs BLOCK. The zero-gain null has fraud probability 1/2."""
    rng = np.random.default_rng(seed)
    active, shadow = Decision("APPROVE", "APPROVE"), Decision("BLOCK", "REVIEW")
    result = {}
    for scenario in ("global_null", "mixed", "correlated"):
        nulls = 6 if scenario == "global_null" else 4
        probability = np.where(np.arange(6) < nulls, 0.5, 0.7)
        fdp = np.zeros((repetitions, 4))
        totals = [0, 0]
        for r in range(repetitions):
            family = SequentialFamily(6)
            draws = rng.random((100, 1 if scenario == "correlated" else 6))
            labels = (draws < probability).astype(int).tolist()
            path = np.empty((100, 6))
            for look, row in enumerate(labels):
                for i, y in enumerate(row):
                    family.update(i, active, shadow, y, 25.0)
                path[look] = family.p_star
            for j, method in enumerate(("BH", "BY")):
                reject = family.q_values(method) <= 0.05
                count = int(reject.sum())
                totals[j] += count
                fdp[r, j + 2] = first_fdp(path, nulls, method)
                fdp[r, j] = reject[:nulls].sum() / max(1, count)
        result[scenario] = {
            "BH": float(fdp[:, 0].mean()),
            "BY": float(fdp[:, 1].mean()),
            "BH_early": float(fdp[:, 2].mean()),
            "BY_early": float(fdp[:, 3].mean()),
            "bh_count": totals[0],
            "by_count": totals[1],
        }
    return result
