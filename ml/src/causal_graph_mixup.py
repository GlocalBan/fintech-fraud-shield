"""CPU-only graph ablations and training-only environment interventions.

Degree and missingness suggest candidate environment features, not identified
confounders. Stable candidates carry no causal guarantee. This is a feature
space analogue of causal mixup without neural message passing.
"""

import hashlib
from dataclasses import dataclass
from typing import cast

import numpy as np
from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]
from sklearn.tree import DecisionTreeClassifier  # type: ignore[import-untyped]

from ml.src import delayed_feedback as df
from ml.src import streaming_entity_graph as graph
from ml.src.calibrate_and_policy import reliability
from ml.src.contextual_ope import _usd

DEGREES = tuple(graph.COLUMNS.index("degree_" + period) for period in ("day", "week"))
BASELINE = "pfl_1hop"
VANILLA = "graph_2hop_vanilla"
CAPPED = "graph_2hop_hub_capped"
MIXUP = "graph_2hop_causal_mixup"


@dataclass(frozen=True)
class Discovery:
    stable: tuple[int, ...]
    environment: tuple[int, ...]
    thresholds: tuple[float, ...]
    fingerprint: str


def _fingerprint(x, y):
    digest = hashlib.sha256()
    for values in (x, y):
        digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def fit_environment_discovery(train_graph_features, train_labels, cfg):
    """Learn hub cutoffs and candidate coordinates using training rows alone."""
    x, y = np.asarray(train_graph_features), np.asarray(train_labels)
    if (
        x.ndim != 2
        or x.shape[1] != len(graph.COLUMNS)
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.array_equal(np.unique(y), [0, 1])
    ):
        raise ValueError("Expected aligned finite training data with both classes")
    q = cfg["discovery"]["hub_quantile"]
    thresholds = tuple(max(1.0, float(np.quantile(x[:, j], q))) for j in DEGREES)
    # Reducing the second axis of a matrix leaves one boolean per row.
    hub = cast("np.ndarray[tuple[int], np.dtype[np.bool_]]", (x[:, DEGREES] >= thresholds).any(axis=1))
    environment = set(DEGREES)
    environment.update((len(graph.COLUMNS) - 2, len(graph.COLUMNS) - 1))
    # Within each label stratum, screen neighborhood summaries for a
    # standardized shift between high-degree and ordinary contexts.
    for label in (0, 1):
        cohort = x[y == label]
        high = hub[y == label]
        if high.sum() < 2 or (~high).sum() < 2:
            continue
        gap = abs(cohort[high].mean(axis=0) - cohort[~high].mean(axis=0))
        for j in range(graph.TWO_HOP.start, graph.TWO_HOP.stop):
            if gap[j] > cfg["discovery"]["min_shift_sd"] * cohort[:, j].std():
                environment.add(j)
    stable = tuple(i for i in range(x.shape[1]) if i not in environment)
    return Discovery(stable, tuple(sorted(environment)), thresholds, _fingerprint(x, y))


def apply_causal_mixup(x_train, y_train, discovery, cfg, rng):
    """Mix only candidate environment columns with a different training context."""
    if _fingerprint(x_train, y_train) != discovery.fingerprint:
        raise ValueError("Mixup requires the original training cohort")
    x = np.array(x_train, dtype=float, copy=True)
    alpha = cfg["discovery"]["mix_alpha"]
    weight = rng.beta(alpha, alpha, size=(len(x), 1))
    cols = discovery.environment
    # A randomized cycle prevents any row from donating to itself.
    order = rng.permutation(len(x))
    donors = np.empty_like(order)
    donors[order] = np.roll(order, 1)
    x[:, cols] = weight * x[:, cols] + (1 - weight) * x[donors][:, cols]
    return x, np.array(y_train, copy=True)


def _capped(x, discovery):
    out = x.copy()
    for j, threshold in zip(DEGREES, discovery.thresholds, strict=True):
        # Degree, neighbor count and activity are extensive. Exposure is a mean.
        damp = threshold / np.maximum(threshold, x[:, j])
        out[:, [j - 3, j - 2, j]] *= damp[:, None]
    return out


@dataclass(frozen=True)
class Panel:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray


def _subset(panel, mask):
    return Panel(panel.t[mask], panel.x[mask], panel.y[mask])


def _synthetic_period(cfg, per_day, start, end, *, shifted):
    """Pair latent populations, amounts and outcomes across defensive stress scenarios."""
    rng = np.random.default_rng(cfg["seed"] + start)
    n = per_day * (end - start)
    t = start * df.DAY + np.arange(n) * df.DAY // per_day
    cards = rng.integers(0, max(200, per_day * 4), size=n)
    # Shared latent membership drives context and probability. Entity creation
    # never uses chargebacks, labels or a fitted evaluation score.
    group = cards % 10 < 2
    amounts = np.round(rng.lognormal(4 + 0.45 * group, 0.85, n), 2)
    risk = 1 / (1 + np.exp(4.2 - 2.1 * group - 0.5 * (amounts >= 150)))
    y = rng.binomial(1, risk)
    devices = np.where(group, cards % 7, 10 + cards % 83)
    domains = np.where(group, cards % 5, 10 + cards % 61)
    if shifted:
        # Shared environmental hubs and reduced key coverage test invariance.
        devices = 10 + cards % 6
        domains = 10 + cards % 4
    missing = rng.random((n, 2)) < (0.30 if shifted else 0.05)
    keys: list[tuple[str, str | None, str | None]] = [
        graph.entity_keys(int(c), 1, None if md else f"sensor-{d}", None if me else f"group-{m}.test")
        for c, d, m, (md, me) in zip(cards, devices, domains, missing, strict=True)
    ]
    messages = (graph.Message(i, int(t[i]), *keys[i], float(amounts[i])) for i in range(n))
    features, stats = graph.replay(messages, cfg)
    return Panel(t, features, y), stats


def synthetic_panels(cfg, *, per_day=None):
    size = per_day or cfg["study"]["synthetic_per_day"]
    start, end = cfg["train_days"]
    train, _ = _synthetic_period(cfg, size, start, end, shifted=False)
    start, end = cfg["eval_days"]
    envs = {}
    for name, shift in (("clean_env", False), ("shifted_env", True)):
        # A full week of feature-only history precedes the scored period.
        panel, _ = _synthetic_period(cfg, size, start - 7, end, shifted=shift)
        envs[name] = _subset(panel, panel.t >= start * df.DAY)
    return train, envs


def worst_deltas(candidate, baseline, draws):
    """Reselect the most costly environment for each arm inside each paired draw."""
    return candidate[:, draws].sum(axis=2).max(axis=0) - baseline[:, draws].sum(axis=2).max(axis=0)


def _bounds(draws):
    return np.quantile(draws, [0.025, 0.975]).tolist()


def _designs(x, discovery):
    return {BASELINE: x[:, : len(graph.BASE)], VANILLA: x, CAPPED: _capped(x, discovery), MIXUP: x}


def compare(train, envs, cfg, repetitions):
    """Fit once per arm. All paired intervals use identical calendar-day indices."""
    lo, hi = cfg["train_days"]
    start, end = cfg["eval_days"]
    if (
        not envs
        or not np.all((train.t >= lo * df.DAY) & (train.t < hi * df.DAY))
        or (hi + cfg["psmt_days"]) * df.DAY + cfg["embargo_sec"] > start * df.DAY
        or end > cfg["canary_days"][0]
        or cfg["canary_days"][1] * df.DAY >= df.START
    ):
        raise ValueError("Invalid training or evaluation schedule")
    days = np.arange(start, end)
    for panel in envs.values():
        if not np.array_equal(np.unique(panel.t // df.DAY), days) or len(np.unique(panel.y)) != 2:
            raise ValueError("Incomplete forward cohort")
    discovery = fit_environment_discovery(train.x, train.y, cfg)
    design = _designs(train.x, discovery)
    design[MIXUP], _ = apply_causal_mixup(train.x, train.y, discovery, cfg, np.random.default_rng(cfg["seed"]))
    test = {name: _designs(panel.x, discovery) for name, panel in envs.items()}
    spec = cfg["study"]
    draws = np.random.default_rng(cfg["seed"]).integers(len(days), size=(repetitions, len(days)))
    losses: dict[str, np.ndarray] = {}
    arms = {}
    for arm, features in design.items():
        model = DecisionTreeClassifier(
            max_depth=spec["max_depth"],
            min_samples_leaf=spec["min_samples_leaf"],
            class_weight=None,
            random_state=cfg["seed"],
        ).fit(features, train.y)
        daily = []
        rows = {}
        for i, (name, panel) in enumerate(envs.items()):
            p = model.predict_proba(test[name][arm])[:, 1]
            _, cost = _usd(panel.y, panel.x[:, 0], p)
            totals = np.bincount(panel.t // df.DAY - start, weights=cost, minlength=len(days))
            daily.append(totals)
            delta = totals - losses[BASELINE][i] if arm != BASELINE else np.zeros_like(totals)
            rows[name] = {
                "pr_auc": float(average_precision_score(panel.y, p)),
                "ece": float(reliability(panel.y, p)[1]),
                "usd": float(cost.sum()),
                "delta": float(delta.sum()),
                "ci": _bounds(delta[draws].sum(axis=1)),
            }
        losses[arm] = np.stack(daily)
        max_loss = float(losses[arm].sum(axis=1).max())
        rows["worst"] = {
            "usd": max(rows[name]["usd"] for name in envs),
            "delta": max_loss - float(losses[BASELINE].sum(axis=1).max()),
            "ci": _bounds(worst_deltas(losses[arm], losses[BASELINE], draws)),
        }
        arms[arm] = rows
    # Mixup vs vanilla isolates the intervention from the graph feature gain.
    effect = worst_deltas(losses[MIXUP], losses[VANILLA], draws)
    return {
        "train": len(train.t),
        "eval": len(next(iter(envs.values())).t),
        "arms": arms,
        "hub_thresholds": discovery.thresholds,
        "environment": [graph.COLUMNS[i] for i in discovery.environment],
        "worst_mixup_vs_vanilla_ci": _bounds(effect),
    }


def development_study(cfg):
    """Real email-only replay. The device branch is NOT_VERIFIED."""
    frame = graph.load_development_graph_frame(cfg)
    t = frame.tx_ts.to_numpy(dtype=np.int64)
    days = t // df.DAY
    start, end = cfg["eval_days"]
    if days.max() >= end:
        raise ValueError("Unexpected post-evaluation data")
    x, stats = graph.replay(graph.development_messages(frame), cfg)
    train = (days >= cfg["train_days"][0]) & (days < cfg["train_days"][1])
    evaluation = (days >= start) & (days < end)
    panel = Panel(t, x, frame.label.to_numpy(dtype=np.int64))
    result = compare(
        _subset(panel, train), {"development": _subset(panel, evaluation)}, cfg, cfg["study"]["study_repetitions"]
    )
    stats.update(
        email_events=int((x[:, -1] == 0).sum()),
        device_events=int((x[:, -2] == 0).sum()),
        with_neighbors_day=int((x[:, graph.TWO_HOP.start] > 0).sum()),
        with_neighbors_week=int((x[:, graph.TWO_HOP.start + 4] > 0).sum()),
        peak_degree=int(x[:, DEGREES].max()),
    )
    return {**result, "graph": stats, "device_branch_status": frame.attrs["device_branch_status"]}
