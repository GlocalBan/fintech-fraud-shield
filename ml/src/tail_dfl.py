"""One-hop CPU probability model, tail-local decision residuals and Mondrian IVAP."""

from dataclasses import dataclass

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]

from ml.src import streaming_entity_graph as graph
from ml.src import venn_abers
from ml.src.calibrate_and_policy import reliability
from ml.src.causal_graph_mixup import BASELINE, Panel
from ml.src.contextual_ope import _usd, paired_interval
from ml.src.delayed_feedback import DAY
from shared.decision_policy import evaluate_batch

DFL = ("tail_spo_plus", "tail_regret_tree")
IVAP = "mondrian_ivap"
BANDS = ("<25", "[25,100)", "[100,500)", ">=500")


def bins(amount):
    return np.searchsorted([25, 100, 500], amount, side="right")


def realized_cost_vector(y, amount):
    labels, amounts = np.broadcast_arrays(y, amount)
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Binary labels required")
    return evaluate_batch(labels.ravel(), amounts.ravel())[1].reshape((*labels.shape, 3))


def min_action(cost):
    """Indices in APPROVE, REVIEW, BLOCK order. Prefer the last minimizer."""
    return 2 - np.argmin(np.asarray(cost)[..., ::-1], axis=-1)


def spo_plus_loss_and_grad(c_hat, c_true):
    """Elmachtoub & Grigas (2022), SPO+ for minimization over the action simplex."""
    reflected = 2 * np.asarray(c_hat) - c_true
    eye = np.eye(3)
    diff = eye[min_action(c_true)] - eye[min_action(reflected)]
    return (reflected * diff).sum(axis=-1), 2 * diff


def _design(x, mean, scale):
    return np.column_stack((np.ones(len(x)), (x - mean) / scale))


def _spo(x, p, y, spec):
    # Restrict the vector residual to the policy cost line. This keeps
    # decisions representable by a scalar risk score at every amount.
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
    z = _design(x, mean, scale)
    amount = x[:, 0]
    true = realized_cost_vector(y, amount)
    slope = realized_cost_vector(1, amount) - realized_cost_vector(0, amount)
    theta = np.zeros(z.shape[1])
    best, minimum = theta.copy(), np.inf
    for step in range(256):
        raw = p + z @ theta
        costs = evaluate_batch(np.clip(raw, 0, 1), amount)[1]
        loss, grad = spo_plus_loss_and_grad(costs, true)
        value = loss.mean() + spec["l2"] * (theta @ theta) / 2
        if not np.isfinite(value):
            raise ValueError("Non-finite SPO+ objective")
        if value < minimum:
            best, minimum = theta.copy(), value
        # Use the interior derivative at clip boundaries and zero outside.
        active = (raw >= 0) & (raw <= 1)
        direction = z.T @ ((grad * slope).sum(axis=1) * active) / len(x) + spec["l2"] * theta
        theta -= (1e-4 / np.sqrt(step + 1)) * direction
        theta /= max(1.0, float(np.linalg.norm(theta)))
    return lambda rows: _design(rows, mean, scale) @ best


def _tree(x, p, y, spec):
    """Minimize leaf regret over a fixed menu of score offsets. Search all distinct cuts."""
    offsets = np.asarray(spec["offsets"])
    oracle = realized_cost_vector(y, x[:, 0]).min(axis=1)
    regret = np.column_stack([_usd(y, x[:, 0], np.clip(p + d, 0, 1))[1] - oracle for d in offsets])
    size, positives = spec["min_samples_leaf"], spec["min_positives_leaf"]

    def build(ids, depth):
        total = regret[ids].sum(axis=0)
        best = total.min()
        split = None
        if depth < spec["max_depth"] and len(ids) >= 2 * size:
            for j in range(x.shape[1]):
                order = ids[np.argsort(x[ids, j], kind="stable")]
                values = x[order, j]
                hits = y[order].cumsum()
                cuts = np.arange(size, len(ids) - size + 1)
                cuts = cuts[
                    (values[cuts - 1] < values[cuts])
                    & (hits[cuts - 1] >= positives)
                    & (hits[-1] - hits[cuts - 1] >= positives)
                ]
                if not len(cuts):
                    continue
                left = regret[order].cumsum(axis=0)[cuts - 1]
                risk = left.min(axis=1) + (total - left).min(axis=1)
                k = risk.argmin()
                if risk[k] < best - 1e-8:
                    best = risk[k]
                    split = j, values[cuts[k] - 1]
        if split is None:
            return lambda rows: np.full(len(rows), offsets[total.argmin()])
        feature, threshold = split
        mask = x[ids, feature] <= threshold
        low, high = build(ids[mask], depth + 1), build(ids[~mask], depth + 1)
        return lambda rows: np.where(rows[:, feature] <= threshold, low(rows), high(rows))

    return build(np.arange(len(y)), 0)


@dataclass
class Mondrian:
    maps: dict

    @property
    def status(self):
        return ["FITTED" if i in self.maps else "INSUFFICIENT_EVIDENCE" for i in range(4)]

    def predict(self, p, amount):
        out = p.copy()
        groups = bins(amount)
        for i, mapping in self.maps.items():
            mask = groups == i
            if mask.any():
                lo, hi = mapping.bounds(p[mask])
                out[mask] = hi / (1 + hi - lo)
        return out


def mondrian(p, amount, y, minimum):
    maps = {}
    for i in range(4):
        mask = bins(amount) == i
        if minimum <= y[mask].sum() < mask.sum():
            maps[i] = venn_abers.fit(p[mask], y[mask], split="validation")
    return Mondrian(maps)


def _prob(model, x):
    return np.asarray(model.booster_.predict(x[:, : model.n_features_in_], num_threads=1))


@dataclass
class Models:
    backbone: LGBMClassifier
    residuals: dict
    calibration: Mondrian

    def predict(self, x):
        p = _prob(self.backbone, x)
        out = {BASELINE: p}
        mask = x[:, 0] >= 500
        for name, residual in self.residuals.items():
            scores = p.copy()
            scores[mask] = np.clip(p[mask] + residual(x[mask, : len(graph.BASE)]), 0, 1)
            out[name] = scores
        out[IVAP] = self.calibration.predict(p, x[:, 0])
        return out


def fit(train, cal, cfg, *, control=False):
    for data, period in ((train, "train_days"), (cal, "calibration_days")):
        start, stop = cfg[period]
        if not len(data.t) or data.t.min() < start * DAY or data.t.max() >= stop * DAY:
            raise ValueError("Unexpected fit window")
    spec = cfg["tail"]
    model = LGBMClassifier(
        n_estimators=spec["estimators"],
        num_leaves=2 if control else 31,
        learning_rate=0.1,
        scale_pos_weight=1,
        random_state=42,
        n_jobs=1,
        verbose=-1,
        device_type="cpu",
        deterministic=True,
        force_col_wise=True,
    )
    model.fit(train.x[:, : 1 if control else len(graph.BASE)], train.y)
    mask = cal.x[:, 0] >= 500
    x, y = cal.x[mask, : len(graph.BASE)], cal.y[mask]
    if len(y) < spec["min_samples_leaf"] or not spec["min_positives_leaf"] <= y.sum() < len(y):
        raise ValueError("Insufficient calibration tail support")
    predictions = _prob(model, cal.x)
    p = predictions[mask]
    residuals = {DFL[0]: _spo(x, p, y, spec), DFL[1]: _tree(x, p, y, spec)}
    calibration = mondrian(predictions, cal.x[:, 0], cal.y, spec["min_calibration_positives"])
    return Models(model, residuals, calibration)


def control(cfg):
    """An amount-only model fits the body rate but cannot resolve the two distinct tail rates."""

    def period(name):
        first, end = cfg[name]
        i = np.arange(500 * (end - first))
        j = i % 500
        x = np.zeros((len(i), len(graph.COLUMNS)))
        x[:, 0] = np.where(j < 400, 20, 600)
        x[:, 1] = j // 50 % 2
        positives = np.where(j < 400, 1, np.where(j < 450, 2, 30))
        return Panel(first * DAY + i * DAY // 500, x, (j % 50 < positives).astype(int))

    return period("train_days"), period("calibration_days"), period("eval_days")


def tail_metrics(panel, scores, base, cfg, reps):
    """Use the same calendar, including days without tail transactions, for all contrasts."""
    mask = panel.x[:, 0] >= 500
    y, a, p, q = panel.y[mask], panel.x[mask, 0], scores[mask], base[mask]
    days = panel.t // DAY
    index = days[mask] - days.min()
    n = int(days.max() - days.min() + 1)
    seed = cfg["seed"]

    def daily(values):
        return np.bincount(index, weights=values, minlength=n)

    usd = _usd(y, a, p)[1]
    ref = daily(_usd(y, a, q)[1])
    delta = daily(usd) - ref
    draws = np.random.default_rng(seed).integers(n, size=(reps, n))
    totals = delta[draws].sum(axis=1)
    row = {
        "n": len(y),
        "positives": int(y.sum()),
        "usd": float(usd.sum()),
        "delta": float(delta.sum()),
        "ci": paired_interval(delta, reps, seed),
        "family_ci": np.quantile(totals, [0.0125, 0.9875]).tolist(),
        "ni_ci": paired_interval(delta - cfg["tail"]["ni_margin"] * ref, reps, seed),
        "bias_ratio": None,
        "abs_bias": None,
        "bias_delta_ci": None,
        "ece": None,
        "pr_auc": None,
        "high_risk_recall": None,
    }
    if y.sum():
        ratio = float(p.sum() / y.sum())
        row.update(
            bias_ratio=ratio,
            abs_bias=abs(ratio - 1),
            ece=reliability(y, p)[1],
            pr_auc=float(average_precision_score(y, p)),
            high_risk_recall=float((p[y == 1] >= 0.10).mean()),
        )
        hits = daily(y)[draws].sum(axis=1)
        if hits.min() > 0:
            gap = abs(daily(p)[draws].sum(axis=1) / hits - 1) - abs(daily(q)[draws].sum(axis=1) / hits - 1)
            row["bias_delta_ci"] = np.quantile(gap, [0.025, 0.975]).tolist()
    return row
