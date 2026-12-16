"""Inference state for the pinned SHAP 0.54.1 extension and WAVE_03 isotonic calibrator."""

import base64
import math
import zlib
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IntervalMap:
    lower_keys: list[float]
    lower_values: list[float]
    upper_keys: list[float]
    upper_values: list[float]

    def __post_init__(self):
        for keys, values in ((self.lower_keys, self.lower_values), (self.upper_keys, self.upper_values)):
            if (
                len(keys) + 1 != len(values)
                or not all(map(math.isfinite, keys))
                or keys != sorted(set(keys))
                or values != sorted(values)
                or not all(0 <= x <= 1 for x in values)
            ):
                raise ValueError("Invalid Venn-Abers lookup")

    def dump(self):
        # Preserve tie positions exactly. Encode IEEE-754 arrays instead of rounded JSON decimals.
        def pack(values):
            data = np.array(values, dtype="<f8").tobytes()
            return base64.b64encode(zlib.compress(data, level=9)).decode("ascii")

        return [pack(x) for x in (self.lower_keys, self.lower_values, self.upper_keys, self.upper_values)]

    @classmethod
    def load(cls, arrays):
        return cls(
            *(np.frombuffer(zlib.decompress(base64.b64decode(a, validate=True)), dtype="<f8").tolist() for a in arrays)
        )

    def interval(self, score):
        if not math.isfinite(score):
            raise ValueError("Nonfinite score")
        lo = self.lower_values[bisect_right(self.lower_keys, score)]
        hi = self.upper_values[bisect_left(self.upper_keys, score)]
        if lo > hi:
            raise ValueError("Crossed Venn-Abers bounds")
        return lo, hi

    def bounds(self, scores):
        if np.shape(scores) == (1,):
            lo, hi = self.interval(float(scores[0]))
            return np.array([lo]), np.array([hi])
        lo = np.asarray(self.lower_values)[np.searchsorted(self.lower_keys, scores, side="right")]
        hi = np.asarray(self.upper_values)[np.searchsorted(self.upper_keys, scores, side="left")]
        if np.any(lo > hi) or not np.isfinite(scores).all():
            raise ValueError("Invalid Venn-Abers inputs")
        return lo, hi


def escalate(action, amount, width, delta):
    return "REVIEW" if action == "APPROVE" and amount >= 500 and width > delta else action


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


@dataclass(frozen=True)
class Curve:
    """Piecewise linear, constant outside the validation score range."""

    x: list[float]
    y: list[float]
    offset: float

    def __post_init__(self):
        if not (
            self.x
            and len(self.x) == len(self.y)
            and sorted(set(self.x)) == self.x
            and sorted(self.y) == self.y
            and all(0 <= v <= 1 for v in self.x + self.y)
            and math.isfinite(self.offset)
        ):
            raise ValueError("Invalid calibration knots")

    def scalar(self, score):
        if not 0 <= score <= 1:
            raise ValueError("Invalid probability")
        j = bisect_right(self.x, score)
        value = self.y[max(j - 1, 0)]
        if 0 < j < len(self.x):
            frac = (score - self.x[j - 1]) / (self.x[j] - self.x[j - 1])
            value += frac * (self.y[j] - self.y[j - 1])
        return min(1.0, max(0.0, value + self.offset))

    def predict(self, score):
        return np.clip(np.interp(score, self.x, self.y) + self.offset, 0, 1)


@dataclass(frozen=True)
class SliceMap:
    pooled: Curve
    low: Curve
    high: Curve
    strength: float

    def __post_init__(self):
        if not 0 <= self.strength <= 1:
            raise ValueError("Invalid shrinkage coefficient")

    @classmethod
    def load(cls, params):
        return cls(Curve(**params["pooled"]), Curve(**params["low"]), Curve(**params["high"]), params["strength"])

    def scalar(self, score, amount, sliced):
        point = self.pooled.scalar(score)
        if not sliced:
            return point
        local = self.high if amount >= 500 else self.low
        return point + self.strength * (local.scalar(score) - point)

    def predict(self, scores, amounts, sliced):
        if len(scores) == 1:
            return np.array([self.scalar(float(scores[0]), float(amounts[0]), sliced)])
        point = self.pooled.predict(scores)
        if not sliced:
            return point
        local = np.where(amounts >= 500, self.high.predict(scores), self.low.predict(scores))
        return point + self.strength * (local - point)


@dataclass(frozen=True)
class SmoothMap:
    """Platt on the mixture logit with one optional log-amount term."""

    beta: tuple[float, float, float]
    log_amt_center: float

    def __post_init__(self):
        if (
            not 0 <= self.log_amt_center <= math.log1p(5000.0)
            or len(self.beta) != 3
            or not all(map(math.isfinite, self.beta))
            or self.beta[1] <= 0
        ):
            raise ValueError("Invalid Platt coefficients")

    def scalar(self, score, amount):
        if not math.isfinite(score) or not math.isfinite(amount) or amount < 0:
            raise ValueError("Invalid Platt input")
        a, b, c = self.beta
        z = a + b * score + c * (math.log1p(min(amount, 5000.0)) - self.log_amt_center)
        q = math.exp(-abs(z))
        return 1 / (1 + q) if z >= 0 else q / (1 + q)

    def predict(self, raw, amounts, sliced=False):
        if len(raw) == 1:
            p = min(max(float(raw[0]), 1e-6), 1 - 1e-6)
            return np.array([self.scalar(math.log(p) - math.log1p(-p), float(amounts[0]))])
        a, b, c = self.beta
        z = (
            a
            + b * log_odds(raw)
            + c * (np.log1p(np.minimum(np.asarray(amounts, dtype=float), 5000.0)) - self.log_amt_center)
        )
        return np.exp(-np.logaddexp(0.0, -z))
