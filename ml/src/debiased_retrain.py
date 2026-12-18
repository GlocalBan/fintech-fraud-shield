"""Expanding delayed-feedback replay. Canon 04 Kill-Trap 1 excludes divergent raw uPU risk.

The development labels are real. Delays and standard alerts are simulated in both
panels. Only positives can arrive before maturity outside the reviewed stream.
"""

from dataclasses import dataclass, replace

import numpy as np
from sklearn.tree import DecisionTreeClassifier  # type: ignore[import-untyped]

from ml.src import delayed_feedback as df
from ml.src.closed_loop_sim import card_keys, daily_metrics, development

EPS = 1e-6
ARMS = ("naive", "fnw", "fnc", "es_dfm", "dual_classifier")


@dataclass
class Panel:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    cards: np.ndarray
    delay: np.ndarray
    review: np.ndarray
    synthetic: bool


def _panel(t, x, y, cards, rng, synthetic):
    # Preassigned standard analyst alerts depend on transaction features only.
    review = (x[:, 2] >= 4) | ((x[:, 0] >= 200) & (x[:, 2] >= 1))
    delay = rng.integers(1, 31, len(t)) * df.DAY
    return Panel(t, x, y, cards, delay, review, synthetic)


def synthetic_panel(cfg, n=60000):
    rng = np.random.default_rng(cfg["seed"])
    t = np.arange(n, dtype=np.int64) * (149 * df.DAY) // n
    amount = rng.lognormal(4, 0.9, n).round(2)
    velocity = rng.poisson(1.5, n)
    signal = rng.random(n)
    x = np.column_stack((amount, rng.binomial(velocity, 0.2), velocity, signal))
    risk = -4.4 + 3 * signal + 0.45 * velocity + 0.55 * (amount > 200)
    y = rng.binomial(1, 1 / (1 + np.exp(-risk)))
    return _panel(t, x, y, rng.integers(0, 3000, n), rng, True)


def development_panel(cfg):
    t, y, x, card, addr = development(cfg)
    return _panel(t, x, y, card_keys(card, addr), np.random.default_rng(cfg["seed"]), False)


def _bounded(p):
    if not np.isfinite(p).all():
        raise ValueError("Non-finite probability")
    return np.clip(p, EPS, 1 - EPS)


def fnw_weights(labels, scores):
    p = _bounded(scores)
    return np.clip((1 + p) * np.where(labels, 1.0, 1 - p), EPS, 2.0)


def fnc(scores):
    p = np.asarray(scores, dtype=float)
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid biased probability")
    return _bounded(p / np.maximum(1 - p, EPS))


def es_weights(labels, dp, rn):
    """ES-DFM equations 13-17. Real-negative probability conditions on an initial negative."""
    return np.clip((1 + _bounded(dp)) * np.where(labels, 1.0, _bounded(rn)), EPS, 2.0)


@dataclass(frozen=True, slots=True)
class Record:
    event_id: str
    event_time: int
    available_at: int
    label_source: str
    label_version: int
    generation: int
    parent_model_version: str
    policy_version: str
    p_action: float
    p_observe: float
    sample_weight: float
    is_synthetic: bool
    label: int


def audit_generation_provenance(snapshots):
    """Only resolved labels enter the ledger. Source and first admission stay immutable."""
    previous: dict[str, Record] = {}
    counts = []
    for generation, snapshot in enumerate(snapshots):
        current: dict[str, Record] = {}
        for row in snapshot:
            old = previous.get(row.event_id)
            if (
                not row.event_id
                or row.event_id in current
                or (old is not None and old != row)
                or (old is None and row.generation != generation)
                or row.available_at < row.event_time
                or row.label_version < 1
                or row.label not in (0, 1)
                or not row.parent_model_version
                or not row.policy_version
                or row.label_source not in ("review", "mature", "early", "synthetic")
                or row.is_synthetic != (row.label_source == "synthetic")
                or not (0 < row.p_observe <= 1 and 0 < row.p_action <= 1)
                or not (0 < row.sample_weight < np.inf)
            ):
                raise ValueError("Invalid or replaced label history")
            current[row.event_id] = row
        if not previous.keys() <= current.keys():
            raise ValueError("Missing accumulated labels")
        counts.append(len(current))
        previous = current
    if len(counts) != 3:
        raise ValueError("Expected three generations")
    return counts


def build_rare_tail_canary_mask(train_features, eval_features):
    high = np.quantile(train_features[:, 0], 0.95)
    low = np.quantile(train_features[:, 2], 0.25)
    return (eval_features[:, 0] >= high) & (eval_features[:, 2] <= low)


def _predict(x, y, target, cfg, weights=None):
    model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=60, random_state=cfg["seed"], class_weight=None)
    model.fit(x, y, sample_weight=weights)
    if len(model.classes_) == 1:
        return _bounded(np.full(len(target), float(model.classes_[0])))
    return _bounded(model.predict_proba(target)[:, 1])


@dataclass
class Generation:
    aux: np.ndarray
    recent: np.ndarray
    elapsed: np.ndarray
    base: np.ndarray
    dp: np.ndarray
    rn: np.ndarray
    training: dict
    predictions: dict
    feedback: np.ndarray
    delayed: np.ndarray
    resolved: np.ndarray


def _schedule(cfg):
    train, cal = cfg["base_train_days"], cfg["calibration_days"]
    windows = cfg["generation_windows_days"]
    start, end = cfg["canary_days"]
    gap = cfg["embargo_sec"]
    if (
        not 0 <= train[0] < train[1]
        or train[1] * df.DAY + gap > cal[0] * df.DAY
        or cal[0] >= cal[1]
        or len(windows) != 3
        or gap < 3 * df.DAY
        or cfg["psmt_days"] != 30
        or (cal[1] + cfg["psmt_days"]) * df.DAY + gap > windows[0][0] * df.DAY
        or any(a >= b or (i and a < windows[i - 1][1]) for i, (a, b) in enumerate(windows))
        or windows[-1][1] * df.DAY + gap > start * df.DAY
        or not start < end <= df.START / df.DAY
    ):
        raise ValueError("Training, calibration, evaluation or canary overlap")
    return windows


def fit_generation(panel, cfg, generation, target):
    """Use one forward fold per generation. No fold outcome feeds its auxiliary models."""
    day = _schedule(cfg)[generation][0]
    asof = day * df.DAY - cfg["embargo_sec"]
    mature = asof - cfg["psmt_days"] * df.DAY
    # Allow seven days for the first elapsed-time snapshot in all arms.
    stop = asof - 7 * df.DAY
    t, x, y = panel.t, panel.x, panel.y
    ids = np.flatnonzero(t < stop)
    review = panel.review[ids]
    known = ids[review | (t[ids] < mature)]
    recent = ids[~review & (t[ids] >= mature)]
    aux = ids[~review & (t[ids] < mature - cfg["psmt_days"] * df.DAY - cfg["embargo_sec"])]
    age = (asof - t[recent]) // df.DAY
    # Synthetic short follow-up freezes at 7-14 days until full maturity.
    elapsed = np.minimum(age, 7 + recent % 8) if panel.synthetic else age
    visible = panel.delay[recent] <= elapsed * df.DAY
    observed = np.zeros(len(recent), dtype=int)
    observed[visible] = y[recent[visible]]
    resolved = np.concatenate((known, recent[observed == 1]))

    # First sample at e=7..10 days. Later positives generate a correction on arrival.
    # Train dp on all auxiliary events and rn only on their initial negatives.
    aux_e = 7 + (aux // 8) % 4
    fold_e = np.minimum(elapsed, 7 + (recent // 8) % 4)
    horizon = fold_e * df.DAY
    aux_x = np.column_stack((x[aux], aux_e))
    fold_x = np.column_stack((x[recent], fold_e))
    delayed_positive = (y[aux] == 1) & (panel.delay[aux] > aux_e * df.DAY)
    initial_negative = delayed_positive | (y[aux] == 0)
    base = _predict(x[aux], y[aux], x[recent], cfg)
    dp = _predict(aux_x, delayed_positive, fold_x, cfg)
    rn = _predict(aux_x[initial_negative], 1 - y[aux][initial_negative], fold_x, cfg)
    training = {}
    predictions = {}

    def learn(arm, rows, labels, weights):
        training[arm] = rows, labels, weights
        return _predict(x[rows], labels, target, cfg, weights)

    order = np.concatenate((known, recent))
    truth = np.concatenate((y[known], observed))
    unit = np.ones(len(order))
    predictions["naive"] = learn("naive", order, truth, unit)

    # Keep resolved history at unit weight. Each recent event contributes one
    # initial label and at most one distinct delayed-positive correction.
    for arm in ("fnw", "es_dfm"):
        initial = (
            (panel.delay[recent] <= horizon) & (observed == 1)
            if arm == "es_dfm"
            else np.zeros_like(observed, dtype=bool)
        )
        corrected = (observed == 1) & ~initial
        offsets = np.concatenate((np.arange(len(recent)), np.flatnonzero(corrected)))
        labels = np.concatenate((initial.astype(int), observed[corrected]))
        weights = fnw_weights(labels, base[offsets]) if arm == "fnw" else es_weights(labels, dp[offsets], rn[offsets])
        predictions[arm] = learn(
            arm,
            np.concatenate((known, recent[offsets])),
            np.concatenate((y[known], labels)),
            np.concatenate((np.ones(len(known)), weights)),
        )

    # FNC inverts the odds of the whole biased stream, including historical pairs.
    positives = order[truth == 1]
    biased = np.concatenate((order, positives))
    labels = np.concatenate((np.zeros(len(order)), np.ones(len(positives))))
    predictions["fnc"] = fnc(learn("fnc", biased, labels, np.ones(len(biased))))

    # Standard deterministic REVIEW feedback never receives an IPS multiplier.
    alerts = known[panel.review[known]]
    delayed = ids[t[ids] < mature]
    feedback_p = _predict(x[alerts], y[alerts], target, cfg)
    delayed_p = _predict(x[delayed], y[delayed], target, cfg)
    training["dual_classifier"] = known, y[known], np.ones(len(known))
    predictions["dual_classifier"] = 0.5 * feedback_p + 0.5 * delayed_p
    return Generation(aux, recent, elapsed, base, dp, rn, training, predictions, feedback_p, delayed_p, resolved)


def _accumulate(history, panel, fit, generation, cfg):
    """Store first verified arrivals once. Provisional negatives are never ground truth."""
    asof = cfg["generation_windows_days"][generation][0] * df.DAY - cfg["embargo_sec"]
    for idx in fit.resolved:
        if idx in history:
            continue
        t = int(panel.t[idx])
        label = int(panel.y[idx])
        source, lag = "mature", cfg["psmt_days"] * df.DAY
        if panel.review[idx]:
            source, lag = "review", 0
        elif label and (not panel.synthetic or panel.delay[idx] <= (7 + idx % 8) * df.DAY):
            source, lag = "early", int(panel.delay[idx])
        if t + lag > asof:
            raise ValueError("Premature label")
        history[idx] = Record(
            str(idx),
            t,
            t + lag,
            "synthetic" if panel.synthetic else source,
            1,
            generation,
            f"g{generation - 1}" if generation else "base",
            "1.1",
            1.0,
            1.0,
            1.0,
            panel.synthetic,
            label,
        )
    # Snapshot the actual training cohort so a dropped row cannot hide in the cache.
    return [history[idx] for idx in fit.resolved]


def training_records(panel, fit, generation, arm, cfg):
    """Stream the exact weighted view separately from the immutable evidence ledger."""
    resolved: dict[int, Record] = {}
    _accumulate(resolved, panel, fit, generation, cfg)
    ids, labels, weights = fit.training[arm]
    cutoff = cfg["generation_windows_days"][generation][0] * df.DAY - cfg["embargo_sec"]
    parent = f"g{generation - 1}" if generation else "base"
    n = len(fit.training["naive"][0])
    for pos, (idx, label, weight) in enumerate(zip(ids, labels, weights, strict=True)):
        row = resolved.get(idx)
        # FNC emits an initial zero for every event. FNW and ES-DFM do
        # this only in the recent cohort for their initial negatives.
        if row is None or row.label != label or (arm == "fnc" and pos < n):
            yield Record(
                str(idx),
                int(panel.t[idx]),
                cutoff,
                "provisional",
                0,
                generation,
                parent,
                "1.1",
                1.0,
                1.0,
                float(weight),
                panel.synthetic,
                int(label),
            )
        else:
            yield replace(row, sample_weight=float(weight))


def _metrics(panel, ids, p):
    y, cards = panel.y[ids], panel.cards[ids]
    ap, _, _, ece, usd = daily_metrics(y, p, panel.x[ids, 0], cards, 100)
    ranks = df.daily_precision(panel.t[ids], y, p, cards, 100)
    if any(r["status"] != "OK" for r in ranks):
        raise ValueError("Missing daily card evidence")
    return {
        "ap": float(ap),
        "ece": float(ece),
        "brier": float(np.mean((p - y) ** 2)),
        "cp": float(np.mean([r["cp"] for r in ranks])),
        "ncp": float(np.mean([r["ncp"] for r in ranks])),
        "usd": float(usd),
    }


def comparison(panel, cfg):
    """Pool untouched forward predictions. Report card precision as a daily mean."""
    windows = _schedule(cfg)
    history: dict[int, Record] = {}
    snapshots = []
    fit_end = []
    cohorts = []
    predictions: dict[str, list[np.ndarray]] = {arm: [] for arm in ARMS}

    def indices(pair):
        a, b = pair
        return np.flatnonzero((panel.t >= a * df.DAY) & (panel.t < b * df.DAY))

    for g, window in enumerate(windows):
        ids = indices(window)
        fit = fit_generation(panel, cfg, g, panel.x[ids])
        snapshots.append(_accumulate(history, panel, fit, g, cfg))
        fit_end.append(max(int(panel.t[rows].max()) for rows, _, _ in fit.training.values()))
        cohorts.append(ids)
        for arm in ARMS:
            predictions[arm].append(fit.predictions[arm])
    counts = audit_generation_provenance(snapshots)
    pooled = np.concatenate(cohorts)
    metrics = {arm: _metrics(panel, pooled, np.concatenate(predictions[arm])) for arm in ARMS}
    mask = build_rare_tail_canary_mask(panel.x[indices(cfg["base_train_days"])], panel.x[indices(cfg["canary_days"])])
    return {
        "verified": counts,
        "fit_end": fit_end,
        "canary": int(mask.sum()),
        "events": len(pooled),
        "metrics": metrics,
    }
