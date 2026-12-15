"""Validation-only post-ONNX probability calibration and empirical USD loss."""

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml
from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

from shared.feature_spec import ROOT

COST = yaml.safe_load((ROOT / "ml/configs/cost_matrix.yaml").read_text(encoding="utf-8"))
policy = json.loads((ROOT / "contracts/decision-policy.json").read_text(encoding="utf-8"))
loss = policy["legacy_v1_0"]["loss"]
if COST != {
    "currency": policy["currency"],
    "FN": loss["FN"]["field"],
    "FP_review": loss["FP_review"],
    "FP_block": loss["FP_block"],
}:
    raise ValueError("Cost matrix drift")


def reliability(y, p):
    bins = np.minimum((p * 15).astype(int), 14)
    return float(np.mean((y - p) ** 2)), float(np.abs(np.bincount(bins, weights=p - y)).sum() / len(y))


@dataclass
class Calibration:
    name: str
    model: Any

    def predict(self, p):
        p = np.asarray(p, dtype=np.float64).reshape(-1)
        if self.name == "raw":
            return p
        if self.name == "isotonic":
            # Cap interpolation gain at 10 so a 1e-6 raw perturbation stays within 1e-5.
            x = self.model.X_thresholds_
            y = self.model.y_thresholds_
            i = np.maximum(np.searchsorted(x, p, side="right") - 1, 0)
            ceiling = 10 * p + np.minimum.accumulate(y - 10 * x)[i]
            return np.minimum(self.model.predict(p), np.maximum(ceiling, y[0]))
        return self.model.predict_proba(p[:, None])[:, 1]


def calibrate(p, y, *, split):
    if split != "validation":
        raise ValueError("Calibration requires validation data")
    p = np.asarray(p, dtype=np.float64)
    candidates = [
        Calibration("isotonic", IsotonicRegression(out_of_bounds="clip").fit(p, y)),
        Calibration("sigmoid", LogisticRegression(alpha=1e-6, max_iter=500).fit(p[:, None], y)),
    ]
    scores = {c.name: reliability(y, c.predict(p)) for c in candidates}
    return min(candidates, key=lambda c: scores[c.name]), scores


def cost(y, p, amount, r, b):
    return np.where(p < r, y * amount, (1 - y) * np.where(p < b, COST["FP_review"], COST["FP_block"]))


def optimize(y, p, amount):
    # Under v1 blocking never saves more than review. The highest feasible block
    # threshold minimizes false blocks, leaving a single scan over tied score groups.
    b = float(np.nextafter(1.0, 0.0))
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p)
    sorted_p = p[order]
    candidates = np.unique(np.r_[np.nextafter(0.0, 1.0), np.nextafter(sorted_p, 1.0)])
    candidates = candidates[candidates < b]
    delta = np.where(y == 1, amount, -COST["FP_review"])
    change = np.r_[0.0, np.cumsum(delta[order])]
    objective = change[np.searchsorted(sorted_p, candidates)]
    return float(candidates[np.flatnonzero(objective == objective.min())[-1]]), b
