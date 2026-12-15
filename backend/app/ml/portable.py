"""Inference state for the pinned SHAP 0.54.1 extension and WAVE_03 isotonic calibrator."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ProbabilityMap:
    """Identity or Platt scaling without importing training dependencies."""

    slope: float | None = None
    intercept: float = 0.0

    def predict(self, p):
        x = np.asarray(p, dtype=np.float64)
        if self.slope is None:
            return x
        return np.exp(-np.logaddexp(0.0, -(self.slope * x + self.intercept)))


@dataclass
class Isotonic:
    x: np.ndarray
    y: np.ndarray
    gain: float

    def predict(self, p):
        i = np.maximum(np.searchsorted(self.x, p, side="right") - 1, 0)
        ceiling = self.gain * p + np.minimum.accumulate(self.y - self.gain * self.x)[i]
        return np.minimum(np.interp(p, self.x, self.y), np.maximum(ceiling, self.y[0]))


@dataclass
class TreeShap:
    trees: tuple
    background: np.ndarray
    offset: np.ndarray

    def shap_values(self, row):
        from shap import _cext  # type: ignore[import-untyped]

        phi = np.zeros((len(row), row.shape[1] + 1, 1))
        # Interventional TreeSHAP, identity transform, no interaction matrix.
        _cext.dense_tree_shap(
            *self.trees,
            row,
            np.isnan(row),
            None,
            self.background,
            np.isnan(self.background),
            len(self.trees[0]),
            self.offset,
            phi,
            0,
            0,
            False,
        )
        return phi[:, :-1, 0]


@dataclass(frozen=True)
class AmountMap:
    beta: tuple[float, float, float, float]

    def __post_init__(self):
        _, b, _, d = self.beta
        if not all(map(math.isfinite, self.beta)) or min(b, b + d * math.log1p(1_000_000)) <= 0:
            raise ValueError("Non-monotone amount calibration")

    def scalar(self, logit, amount):
        a, b, c, d = self.beta
        h = math.log1p(amount)
        z = a + c * h + (b + d * h) * logit
        q = math.exp(-abs(z))
        return 1 / (1 + q) if z >= 0 else q / (1 + q)

    def predict(self, logit, amount):
        a, b, c, d = self.beta
        h = np.log1p(np.asarray(amount, dtype=float))
        return np.exp(-np.logaddexp(0.0, -(a + c * h + (b + d * h) * logit)))


def load_map(params):
    if params["name"] == "amount":
        return AmountMap(tuple(params["beta"]))
    if params["name"] == "sigmoid":
        return ProbabilityMap(params["slope"], params["intercept"])
    if params["name"] == "isotonic":
        return Isotonic(np.asarray(params["x"]), np.asarray(params["y"]), params["gain"])
    raise ValueError("Unsupported calibrator")


def log_odds(p):
    bounded = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(bounded) - np.log1p(-bounded)


def calibrated(cal, raw, amount, neural=False):
    if isinstance(cal, AmountMap):
        z = raw if neural else log_odds(raw)
        if len(z) == 1:
            return np.array([cal.scalar(float(z[0]), float(amount[0]))])
        return cal.predict(z, amount)
    return cal.predict(np.exp(-np.logaddexp(0.0, -raw)) if neural else raw)


class NeuralPath:
    """Average two exact, opposite-order paths from the background to the row in one ONNX call."""

    def __init__(self, session, baseline):
        self.session = session
        self.baseline = np.asarray(baseline, dtype=np.float32)
        i = np.arange(len(baseline))
        self.mask = np.concatenate((i < i[:, None], i >= i[:, None]))
        self.mask = np.vstack((self.mask, np.zeros_like(i, dtype=bool)))

    def shap_values(self, row):
        batch = np.where(self.mask, row, self.baseline)
        scores = self.session.run(None, {"features": batch})[0].ravel()
        n = row.shape[1]
        # First path adds features left-to-right, second removes them in the same order.
        diff = np.diff(scores.astype(float))
        return ((diff[:n] - diff[n:]) / 2)[None, :]
