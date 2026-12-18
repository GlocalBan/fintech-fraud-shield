"""Signed bandit losses, supported policy comparisons and paired day-block inference."""

import numpy as np
from scipy.optimize import minimize  # type: ignore[import-untyped]
from scipy.special import expit  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

from ml.src import debiased_retrain as dr
from ml.src import delayed_feedback as df
from shared.decision_policy import evaluate_batch


def normalize_bandit_loss(usd_loss, min_loss, max_loss):
    values = np.asarray(usd_loss, dtype=float)
    if not (
        np.isfinite([min_loss, max_loss]).all()
        and min_loss < max_loss
        and values.size
        and np.all((values >= min_loss) & (values <= max_loss))
    ):
        raise ValueError("Invalid loss range")
    return (values - max_loss) / (max_loss - min_loss)


def _cap(p, lo=0.1, hi=0.9):
    lower, upper = np.quantile(p, [lo, hi])
    cap = float(upper / lower)
    if not 1 <= cap < np.inf:
        raise ValueError("Invalid propensity cap")
    return cap


def _summary(w, losses):
    if not np.isfinite(w).all() or not w.sum() > 0:
        raise ValueError("Missing positive importance mass")
    return {
        "ips": float(w @ losses / len(w)),
        "snips": float(w @ losses / w.sum()),
        "ess": float(w.sum() ** 2 / (w @ w)),
    }


def estimate_contextual_risk(
    logged_actions, logged_propensities, target_probs, losses, *, support_mask, clip_quantiles=(0.10, 0.90)
):
    """Use the probability of each logged action or an aligned action distribution.

    A false support flag withholds the whole estimand, even if other rows have overlap.
    """
    a = np.asarray(logged_actions)
    p, q, y = (np.asarray(v, dtype=float) for v in (logged_propensities, target_probs, losses))
    mask = np.asarray(support_mask)
    if a.ndim != 1 or not a.size or mask.dtype.kind != "b" or any(v.shape != a.shape for v in (p, y, mask)):
        raise ValueError("Expected aligned bandit feedback")
    if q.ndim == 2:
        if (
            q.shape[0] != len(a)
            or a.dtype.kind not in "iu"
            or np.any((a < 0) | (a >= q.shape[1]))
            or not np.allclose(q.sum(axis=1), 1, rtol=0, atol=1e-12)
            or np.any(q < 0)
        ):
            raise ValueError("Invalid target distribution or action")
        q = q[np.arange(len(a)), a]
    lo, hi = clip_quantiles
    if not (
        0 <= lo < hi <= 1
        and q.shape == a.shape
        and np.all((q >= 0) & (q <= 1))
        and np.all((p >= 0) & (p <= 1))
        and np.all(p[mask] > 0)
    ):
        raise ValueError("Invalid propensity or clipping quantiles")
    fractions = {"unsupported_fraction": float((~mask).mean()), "zero_fraction": float(((q == 0) & mask).mean())}
    if not mask.all():
        return {"status": "NO_EVIDENCE", **fractions}
    if not np.isfinite(y).all() or np.any((p == 1) & (q < 1)) or not np.any(q):
        raise ValueError("No supported target mass or missing outcome")
    w = q / p
    cap = _cap(p[mask], lo, hi)
    return {
        "status": "OK",
        **fractions,
        "cap": cap,
        "above_cap": int(np.sum(w > cap)),
        "raw": _summary(w, y),
        "clipped": _summary(np.minimum(w, cap), y),
    }


def crm_objective(loss, weights, lambda_crm):
    y, w = np.asarray(loss, float), np.asarray(weights, float)
    if (
        y.ndim != 1
        or len(y) < 2
        or y.shape != w.shape
        or not np.all((y >= -1) & (y <= 0))
        or not np.all((w >= 0) & np.isfinite(w))
        or not 0 <= lambda_crm < np.inf
    ):
        raise ValueError("Invalid CRM inputs")
    u = y * w
    return float(u.mean() + lambda_crm * np.sqrt(u.var(ddof=1) / len(u)))


def fit_poem_policy(x, actions, propensities, loss, *, lambda_crm):
    """Fit a binary log-linear policy. Fix the training cap before optimization."""
    x, a, p = np.asarray(x, float), np.asarray(actions), np.asarray(propensities, float)
    if (
        x.ndim != 2
        or len(x) != len(a)
        or not np.isfinite(x).all()
        or a.shape != p.shape
        or a.ndim != 1
        or not np.isin(a, [0, 1]).all()
        or not np.all((p > 0) & (p < 1))
    ):
        raise ValueError("Expected supported binary actions")
    signed = x * (2 * a.astype(float) - 1)[:, None]
    cap = _cap(p)

    def objective(theta):
        return crm_objective(loss, np.minimum(expit(signed @ theta) / p, cap), lambda_crm)

    fit = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", bounds=[(-6.0, 6.0)] * x.shape[1])
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError("CRM optimization failed")
    return fit.x


def paired_interval(daily_delta, repetitions, seed):
    """Resample paired calendar days with replacement, retaining total dollars."""
    values = np.asarray(daily_delta, float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all() or repetitions < 2:
        raise ValueError("Expected finite paired day blocks")
    draws = np.random.default_rng(seed).choice(values, (repetitions, len(values)))
    return np.quantile(draws.sum(axis=1), [0.025, 0.975]).tolist()


def policy_experiment(seed, repetitions, n=16800):
    """Fully supported synthetic cost log. Only REVIEW reveals labels to the classifier."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    usd = rng.uniform(10, 100, n)
    x = np.column_stack((np.ones(n), signal, usd / 100, signal * (usd / 100)))
    y = rng.binomial(1, expit(-3 + 1.6 * signal + usd / 150))
    logging = 0.05 + 0.9 * expit(-1 + signal)
    a = rng.binomial(1, logging)
    p = np.where(a == 1, logging, 1 - logging)
    costs = evaluate_batch(y, usd)[1]
    log_loss = costs[np.arange(n), a]
    stop = n // 2
    train, test = slice(None, stop), slice(stop, None)
    normalized = normalize_bandit_loss(log_loss[train], 0, 100)
    review = np.flatnonzero(a[train])
    clf = LogisticRegression().fit(x[review], y[review])
    estimated = clf.predict_proba(x[test])[:, 1]
    expected = evaluate_batch(estimated, usd[test])[1]
    policies = {"plugin_mar": expit(expected[:, 0] - expected[:, 1])}
    for name, penalty in (("ips", 0.0), ("poem", 2.0)):
        theta = fit_poem_policy(x[train], a[train], p[train], normalized, lambda_crm=penalty)
        policies[name] = expit(x[test] @ theta)
    common_draw = rng.random(n - stop)
    cards = rng.integers(0, 2000, n - stop)
    days = np.arange(n - stop) * 42 // (n - stop)
    arms = {}
    daily = {}
    for name, prob in policies.items():
        chosen = (common_draw < prob).astype(int)
        realized = costs[test][np.arange(n - stop), chosen]
        daily[name] = np.bincount(days, weights=realized)
        estimates = estimate_contextual_risk(
            a[test], p[test], np.column_stack((1 - prob, prob)), log_loss[test], support_mask=np.ones(n - stop, bool)
        )
        arms[name] = {
            "usd": float(realized.sum()),
            "ncp": df.precision(y[test], prob, cards, 100)["ncp"],
            "ess": estimates["raw"]["ess"],
            "ope": estimates,
        }
    for name, row in arms.items():
        delta = daily[name] - daily["ips"]
        row["delta"] = float(delta.sum())
        row["ci"] = paired_interval(delta, repetitions, seed)
    return {"arms": arms, "logging_crm": crm_objective(normalized, np.ones(stop), 2.0), "n": n - stop}


def _usd(y, amount, scores):
    actions = evaluate_batch(scores, amount)[0]
    costs = evaluate_batch(y, amount)[1]
    return actions, np.choose(np.where(actions == "APPROVE", 0, np.where(actions == "REVIEW", 1, 2)), costs.T)


def _tail_metrics(y, amount, scores, blocks):
    """Recompute pooled metrics under paired day multiplicities, respecting score ties."""
    action, loss = _usd(y, amount, scores)
    levels, index = np.unique(scores, return_inverse=True)
    group = len(levels) - 1 - index
    counts = np.zeros((len(y), len(levels)))
    counts[np.arange(len(y)), group] = 1
    mass = blocks @ counts
    hits = blocks @ (counts * y[:, None])
    top = (hits.cumsum(axis=1) / np.maximum(mass.cumsum(axis=1), 1) * hits).sum(axis=1)
    positive = blocks @ y
    recall = blocks @ (y * (action != "APPROVE"))
    bins = np.eye(15)[np.minimum(14, (scores * 15).astype(int))]
    ece = np.abs(blocks @ (bins * (scores - y)[:, None])).sum(axis=1)
    return {
        "recall": np.divide(recall, positive, out=np.full(len(blocks), np.nan), where=positive > 0),
        "high_risk_recall": np.divide(
            blocks @ (y * (scores >= 0.10)), positive, out=np.full(len(blocks), np.nan), where=positive > 0
        ),
        "ap": np.divide(top, positive, out=np.full(len(blocks), np.nan), where=positive > 0),
        "ece": ece / np.maximum(1, blocks.sum(axis=1)),
        "usd": blocks @ loss,
    }


def _canary(panel, ids, accumulation, replacement, repetitions, cfg):
    days = panel.t[ids] // df.DAY - cfg["canary_days"][0]
    size = cfg["canary_days"][1] - cfg["canary_days"][0]
    draws = np.random.default_rng(cfg["seed"]).multinomial(size, np.full(size, 1 / size), size=repetitions)
    blocks = np.vstack((np.ones(len(ids)), draws[:, days]))
    results = {}
    for name, p in (("accumulation", accumulation), ("replacement", replacement)):
        results[name] = _tail_metrics(panel.y[ids], panel.x[ids, 0], p, blocks)
    ci = {}
    valid = {}
    for key, values in results["accumulation"].items():
        diff = values[1:] - results["replacement"][key][1:]
        keep = np.isfinite(diff) & (blocks[1:].sum(axis=1) > 0)
        valid[key] = int(keep.sum())
        ci[key] = np.quantile(diff[keep], [0.025, 0.975]).tolist() if keep.any() else None
    point = {
        arm: {k: float(v[0]) if np.isfinite(v[0]) else None for k, v in row.items()} for arm, row in results.items()
    }
    return {**point, "ci": ci, "valid": valid}


def panel_study(panel, cfg, repetitions):
    """Share each forward fit between H8 and H9. Never select models on canary outcomes."""
    windows = dr._schedule(cfg)
    day = panel.t // df.DAY

    def region(bounds):
        return np.flatnonzero((day >= bounds[0]) & (day < bounds[1]))

    train = region(cfg["base_train_days"])
    tail = region(cfg["canary_days"])
    tail = tail[dr.build_rare_tail_canary_mask(panel.x[train], panel.x[tail])]
    history: dict[int, dr.Record] = {}
    snapshots = []
    cohorts = []
    predictions: dict[str, list[np.ndarray]] = {arm: [] for arm in dr.ARMS}
    generations = []
    rng = np.random.default_rng(cfg["seed"])
    previous = train
    previous_y = panel.y[train]
    end = 0
    for g, window in enumerate(windows):
        ids = region(window)
        fit = dr.fit_generation(panel, cfg, g, panel.x[ids])
        snapshots.append(dr._accumulate(history, panel, fit, g, cfg))
        cohorts.append(ids)
        for arm in dr.ARMS:
            predictions[arm].append(fit.predictions[arm])
        # The preceding model labels the latest 14-day cycle. Only routine
        # analyst decisions supply verified replacements for its pseudo-labels.
        stop = window[0] * df.DAY - cfg["embargo_sec"] - 7 * df.DAY
        latest = np.flatnonzero((panel.t >= stop - 14 * df.DAY) & (panel.t < stop))
        if panel.t[previous].max() >= panel.t[latest].min():
            raise ValueError("Replacement cycle overlap")
        score = dr._predict(panel.x[previous], previous_y, panel.x[latest], cfg)
        pseudo = rng.binomial(1, score)
        reviewed = panel.review[latest]
        pseudo[reviewed] = panel.y[latest[reviewed]]
        previous, previous_y = latest, pseudo
        resolved = fit.resolved
        acc = dr._predict(panel.x[resolved], panel.y[resolved], panel.x[tail], cfg)
        rep = dr._predict(panel.x[latest], pseudo, panel.x[tail], cfg)
        row = _canary(panel, tail, acc, rep, repetitions, cfg)
        generations.append({**row, "accumulation_n": len(resolved), "replacement_n": len(latest)})
        end = max(end, int(panel.t[latest].max()), int(panel.t[resolved].max()))
    verified = dr.audit_generation_provenance(snapshots)
    pooled = np.concatenate(cohorts)
    days = day[pooled] - windows[0][0]
    daily = {}
    h8 = {}
    for arm, parts in predictions.items():
        p = np.concatenate(parts)
        h8[arm] = dr._metrics(panel, pooled, p)
        _, loss = _usd(panel.y[pooled], panel.x[pooled, 0], p)
        daily[arm] = np.bincount(days, weights=loss)
    for arm, metrics in h8.items():
        delta = daily[arm] - daily["naive"]
        metrics["delta"] = float(delta.sum())
        metrics["ci"] = paired_interval(delta, repetitions, cfg["seed"])
    return {
        "events": len(pooled),
        "verified": verified,
        "canary": len(tail),
        "positives": int(panel.y[tail].sum()),
        "generations": generations,
        "fit_end": end,
        "h8": h8,
    }
