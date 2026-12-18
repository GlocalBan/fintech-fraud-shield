"""Event-time feedback and offline measurements for sealed predictions."""

import hashlib
import heapq
import io

import numpy as np

from ml.src.label_maturity import horizon
from shared.decision_policy import evaluate_decision

DAY = 86400
START = 13151880
TYPES = {
    "time": "int64",
    "label": "int64",
    "card": "float32",
    "addr": "float32",
    "rank": "float32",
    **dict.fromkeys(("amount", "logistic", "v12", "native12", "v20", "v21", "v22", "width"), "float64"),
}


def verified_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Input digest mismatch")
    return data


def load_archive(path, expected):
    with np.load(io.BytesIO(verified_bytes(path, expected)), allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(TYPES):
            raise ValueError("Unexpected archive key set")
        data = {k: archive[k] for k in TYPES}
    t = data["time"]
    for k, value in data.items():
        if not t.size or value.shape != (t.size,):
            raise ValueError("Archive length mismatch")
        if value.dtype != TYPES[k] or not np.isfinite(value).all():
            raise ValueError(f"Invalid archive field {k}")
    if t[0] != START or np.any(t[1:] < t[:-1]):
        raise ValueError("Invalid archive time order")
    if not np.isin(data["label"], [0, 1]).all() or np.any(data["amount"] < 0):
        raise ValueError("Invalid label or amount")
    for k in ("v12", "native12", "v20", "v21", "v22", "logistic", "width"):
        if np.any((data[k] < 0) | (data[k] > 1)):
            raise ValueError("Invalid probability or width")
    return data


class Feedback:
    """One terminal observation per authorized event. Only advance() can reveal labels."""

    def __init__(self, psmt_days: int):
        self.window = int(horizon(psmt_days).total_seconds())
        self.now = -1
        self._pending: list[tuple[int, int, str, int]] = []
        self._seen: set[int] = set()
        self.counts = {"early": 0, "mature": 0, "blocked": 0}
        self.positives = {"early": 0, "mature": 0}

    def advance(self, t: int) -> list[int]:
        if t < self.now:
            raise ValueError("Clock moved backwards")
        self.now = t
        released = []
        while self._pending and self._pending[0][0] < t:
            _, key, stream, label = heapq.heappop(self._pending)
            self.counts[stream] += 1
            self.positives[stream] += label
            released.append(key)
        return released

    def submit(self, key: int, t: int, y: int, action: str, delay: int):
        if key in self._seen or t != self.now or y not in (0, 1) or delay < 0:
            raise ValueError("Invalid feedback event")
        if action not in ("APPROVE", "REVIEW", "BLOCK"):
            raise ValueError("Unknown action")
        self._seen.add(key)
        if action == "BLOCK":
            self.counts["blocked"] += 1
            return
        early = action == "REVIEW" and delay < self.window
        due = t + (delay if early else max(delay, self.window))
        heapq.heappush(self._pending, (due, key, "early" if early else "mature", y))

    def decide(self, prob, usd, price):
        # Frozen nominal model. Feedback is measured separately from queue adaptation.
        return evaluate_decision(prob, usd, lambda_queue_penalty=price).action


def chapelle_nll(prob, observed, elapsed, rate):
    p, seen, age = np.broadcast_arrays(prob, observed, elapsed)
    if seen.dtype.kind not in "buif" or not np.isin(seen, [0, 1]).all():
        raise ValueError("Expected binary observation indicators")
    if not np.isfinite(rate) or rate <= 0 or not np.all((0 < p) & (p < 1) & (age >= 0) & np.isfinite(age)):
        raise ValueError("Invalid probability, exposure or rate")
    survival = np.log(p) - rate * age
    return -np.where(seen, survival + np.log(rate), np.logaddexp(np.log1p(-p), survival))


def fit_chapelle_mle(observed, elapsed):
    """Estimate incidence and exponential rate using only the censored panel."""
    from scipy.optimize import minimize  # type: ignore[import-untyped]

    seen, age = np.asarray(observed), np.asarray(elapsed, dtype=float)
    if seen.ndim != 1 or seen.shape != age.shape or not seen.size:
        raise ValueError("Expected aligned observations")
    if not np.any(seen == 1) or not np.any(seen == 0) or not np.any(age > 0):
        raise ValueError("Insufficient censoring or event evidence")

    def objective(theta):
        p = 1 / (1 + np.exp(-theta[0]))
        rate = np.exp(theta[1])
        nll = chapelle_nll(p, seen, age, rate)
        # Conditional probability of eventual fraud among unresolved events.
        posterior = np.where(seen, 1.0, np.exp(np.log(p) - rate * age + nll))
        gradient = [p - posterior.mean(), np.mean(rate * age * posterior - seen)]
        return float(nll.mean()), gradient

    fit = minimize(
        objective,
        [0.0, -np.log(age.max())],
        jac=True,
        method="L-BFGS-B",
        bounds=[(-25, 25), (-15, 15)],
        options={"gtol": 1e-10, "ftol": 1e-14},
    )
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError(f"Joint fit failed: {fit.message}")
    return float(1 / (1 + np.exp(-fit.x[0]))), float(np.exp(fit.x[1]))


def delay_study(seed, horizons, mean, n=100000):
    """Compare a known-rate control with a joint fit at each horizon."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.1
    delay = rng.exponential(mean, n)
    rows = []
    for days in horizons:
        seen = y & (delay <= days)
        naive = float(seen.mean())
        estimate = float(np.clip(naive / -np.expm1(-days / mean), 1e-12, 1 - 1e-12))
        elapsed = np.where(seen, delay, days)
        nll = chapelle_nll(estimate, seen, elapsed, 1 / mean)
        joint_p, rate = fit_chapelle_mle(seen, elapsed)
        rows.append(
            {
                "days": days,
                "truth": float(y.mean()),
                "naive": naive,
                "corrected": estimate,
                "nll": float(nll.mean()),
                "oracle_corrected": estimate,
                "joint_p": joint_p,
                "joint_mean_days": 1 / rate,
                "joint_nll": float(chapelle_nll(joint_p, seen, elapsed, rate).mean()),
            }
        )
    return rows


def precision(y, scores, cards, k):
    if k <= 0 or not len(y) == len(scores) == len(cards):
        raise ValueError("Invalid ranking cohort")
    keys, index = np.unique(cards, return_inverse=True)
    risk, truth = np.full(len(keys), -np.inf), np.zeros(len(keys))
    np.maximum.at(risk, index, scores)
    np.maximum.at(truth, index, y)
    selected = min(k, len(keys))
    possible = min(k, int(truth.sum()))
    hits = int(truth[np.argsort(-risk, kind="stable")[:selected]].sum())
    return {
        "cp": hits / selected if selected else None,
        "ncp": hits / possible if possible else None,
        "status": "OK" if possible else "NO_EVIDENCE",
    }


def daily_precision(times, y, scores, cards, k):
    days = np.asarray(times) // DAY
    if np.any(np.diff(days) < 0):
        raise ValueError("Unordered days")
    return [
        precision(np.asarray(y)[days == day], np.asarray(scores)[days == day], np.asarray(cards)[days == day], k=k)
        for day in np.unique(days)
    ]
