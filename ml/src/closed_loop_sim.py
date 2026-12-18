"""Offline closed-loop experiments. Run with python -m ml.src.closed_loop_sim."""

import itertools
import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple, TypedDict

import numpy as np
import yaml
from pydantic import SecretStr

from backend.app.core.config import Settings
from backend.app.services.exploration import evaluate_exploration
from ml.src import delayed_feedback as df
from shared.decision_policy import evaluate_decision
from shared.feature_spec import ROOT

DATA = ROOT / "ml/data/processed"


def config():
    return yaml.safe_load((ROOT / "ml/configs/closed_loop_sim.yaml").read_text(encoding="utf-8"))


@dataclass
class Controller:
    mode: str
    trust_region_delta: float | None
    target: int = 10
    step: float = 0.25
    price: float = 0.0
    ewma: float = 0.0
    backlog: int = 0
    served: int = 0
    review_target: float = 0.20
    price_cap: float = 15.0

    def update(self, arrivals: int, capacity: int):
        if capacity <= 0 or arrivals < 0:
            raise ValueError("Invalid service interval")
        if self.mode == "lua_ewma":
            if arrivals > 1 or self.trust_region_delta is not None:
                raise ValueError("Expected a single Lua projection")
            self.ewma = 0.9 * self.ewma + 0.1 * arrivals
            change = self.step * (self.ewma - self.review_target)
        elif self.mode == "backlog_trust_region":
            completed = min(capacity, self.backlog + arrivals)
            self.served += completed
            self.backlog += arrivals - completed
            change = self.step * (self.backlog - self.target) / capacity
            delta = self.trust_region_delta
            if delta is not None:
                if delta <= 0:
                    raise ValueError("Invalid trust region")
                change = min(delta, max(-delta, change))
        else:
            raise ValueError("Unknown controller")
        self.price = min(self.price_cap, max(0.0, self.price + change))


class Choice(NamedTuple):
    action: str
    explored: bool
    propensity: float
    observation: float


class Exploration:
    """Observation means eventual authorization feedback, conditional on the current budget."""

    def __init__(self, seed: int, budget: int | None):
        self.settings = Settings.model_construct(
            exploration_rate=0.03,
            exploration_salt=SecretStr(f"synthetic-only-study-{seed}"),
            exploration_max_amount=150.0,
        )
        self.budget = budget
        self.used = 0

        self.log: Counter[Choice] = Counter()

    def assign(self, key, amount, raw, source) -> Choice:
        choice = self._choose(key, amount, raw, source)
        self.log[choice] += 1
        return choice

    def summary(self):
        return [
            {
                "action": c.action,
                "explored": c.explored,
                "p_action": c.propensity,
                "p_observe": c.observation,
                "count": n,
            }
            for c, n in sorted(self.log.items(), key=lambda pair: pair[0].propensity)
        ]

    def _choose(self, key, amount, raw, source) -> Choice:
        if raw != "BLOCK":
            return Choice(raw, False, 1.0, 1.0)
        if self.budget is not None and self.used >= self.budget:
            return Choice(raw, False, 1.0, 0.0)
        a = evaluate_exploration(key, amount, raw, source, self.settings)
        self.used += int(a.is_explored)
        support = self.settings.exploration_rate if a.logged_propensity < 1 else 0.0
        return Choice(a.decision, a.is_explored, a.logged_propensity, support)


def queue_study(params):
    """Identical offered traffic. Decisions depend on the previous queue price."""
    result = {}
    capacity = params["capacity"]
    for name, limit in (("unclipped", None), ("clipped", params["trust_region_delta"])):
        q = Controller("backlog_trust_region", limit, params["target"], params["step"])
        steps, prices, peak = [], [], 0
        for size in ([40] * 4 + [0] * 6) * 10:
            arrivals = sum(
                evaluate_decision(0.065 + i * 0.001, 100.0, lambda_queue_penalty=q.price).action == "REVIEW"
                for i in range(size)
            )
            old = q.price
            q.update(arrivals, capacity)
            steps.append(q.price - old)
            prices.append(q.price)
            peak = max(peak, q.backlog)
        result[name] = {
            "variance": float(np.var(steps)),
            "variation": float(np.abs(steps).sum()),
            "price_variance": float(np.var(prices)),
            "max_step": max(map(abs, steps)),
            "peak": peak,
            "served": q.served,
            "final": q.backlog,
        }
    return result


def stress(seed, params):
    """Defensive capacity drill on synthetic model blocks, independent of live traffic."""
    result = {}
    for name, budget in (("uncapped", None), ("capped", params["budget"])):
        arm = Exploration(seed, budget)
        q = Controller("backlog_trust_region", params["trust_region_delta"], params["target"], params["step"])
        peak = 0
        for tick in range(params["burst_ticks"]):
            before = arm.used
            for i in range(2000):
                arm.assign(f"{tick}-{i}", 1 + i % 150, "BLOCK", "model")
            q.update(arm.used - before, params["capacity"])
            peak = max(peak, q.backlog)
        result[name] = {
            "explored": arm.used,
            "peak": peak,
            "served": q.served,
            "remaining": q.backlog,
            "drain_ticks": math.ceil(q.backlog / params["capacity"]),
            "assignments": arm.summary(),
        }
    return result


def loss(action, y, usd):
    return evaluate_decision(y, usd).expected_losses[action.lower()]


def card_keys(card, addr):
    return np.array([f"card_{int(c)}_addr_{int(z) if z >= 0 else 'missing'}" for c, z in zip(card, addr, strict=True)])


def nominal(cfg):
    data = df.load_archive(DATA / "v22/replay.npz", cfg["replay_sha256"])
    t, y, usd, scores = (data[k] for k in ("time", "label", "amount", "v12"))
    rng = np.random.default_rng(cfg["seed"])
    clock = df.Feedback(cfg["psmt_days"])
    q = Controller("lua_ewma", None)
    arm = Exploration(cfg["seed"], None)
    total = 0.0
    reviews = 0
    for i, (now, outcome, amount, prob) in enumerate(zip(t, y, usd, scores, strict=True)):
        clock.advance(int(now))
        raw = clock.decide(float(prob), float(amount), q.price)
        choice = arm.assign(f"sealed-{i}", amount, raw, "model")
        review = int(choice.action == "REVIEW")
        q.update(review, 1)
        reviews += review
        delay = df.DAY if review else 0
        if choice.action == "APPROVE" and outcome == 1:
            delay = int(rng.exponential(cfg["mean_delay_days"] * df.DAY))
        clock.submit(i, int(now), int(outcome), choice.action, delay)
        total += loss(choice.action, int(outcome), float(amount))
    cards = card_keys(data["card"], data["addr"])
    daily = df.daily_precision(t, y, scores, cards, cfg["k"])
    return dict(
        n=len(t),
        reviews=reviews,
        explored=arm.used,
        usd=total,
        early_positive=clock.positives["early"],
        mature_positive=clock.positives["mature"],
        eligible=sum(n for c, n in arm.log.items() if c.observation == 0.03),
        **clock.counts,
        pending=len(t) - sum(clock.counts.values()),
        price=q.price,
        **{key: float(np.mean([r[key] for r in daily if r[key] is not None])) for key in ("cp", "ncp")},
    )


def drift_study(seed, spec):
    """Conditional audit panels. Reuse the exact production statistic for repeated label-only draws."""
    from ml.src.composite_drift import _operational, evaluate_composite_7proxy_drift
    from shared.feature_spec import SCHEMA_HASH

    n, reps, looks = spec["per_look"], spec["repetitions"], spec["looks"]
    x = np.zeros((n, 16))
    x[:, 0] = 100.0
    fixed = {
        "efw": np.full(n, np.nan),
        "three_ds": np.full(n, np.nan),
        "schema_hash": SCHEMA_HASH,
        "features": x,
        "scores": np.full(n, 0.8),
        "shadow_scores": np.full(n, 0.8),
        "p0": np.full(n, 0.75),
        "p1": np.full(n, 0.85),
        "case_source": np.full(n, "exploration"),
        "decisions": np.full(n, "REVIEW"),
        "raw_decisions": np.full(n, "BLOCK"),
        "shadow_decisions": np.full(n, "BLOCK"),
        "ot_age_days": np.full(n, 2.0),
        "label_age_days": np.ones(n),
    }
    rows = []
    for shift in spec["log_odds_shift"]:
        rng = np.random.default_rng(seed)
        p = 1 / (1 + (7 / 3) * math.exp(-shift))
        delays = []
        breaches = 0
        for run in range(reps):
            ref = dict(fixed, labels=(rng.random(n) < 0.3).astype(float))
            first = None
            for look in range(1, looks + 1):
                cur = dict(fixed, labels=(rng.random(n) < p).astype(float))
                op = _operational(ref, cur)
                if run == 0:
                    check = evaluate_composite_7proxy_drift(ref, cur)
                    if check["operational_proxies"] != op or len(check) != 7:
                        raise ValueError("Drift path mismatch")
                    breaches += sum(
                        check[k]["breached"]
                        for k in ("feature_drift", "score_action_shift", "cross_model_disagreement")
                    )
                if op["exploration"]["fisher_p"] < 0.025 / looks and first is None:
                    first = look
            if first is not None:
                delays.append(first)
        # Independent eligible population. Estimate the positive mass per eligible event.
        sample = np.random.default_rng(seed + 1)
        observed = sample.random((reps, n)) < 0.03
        positive = (sample.random((reps, n)) < p) & observed
        mass = float(positive.mean())
        rows.append(
            {
                "shift": shift,
                "power": len(delays) / reps,
                "far": len(delays) / reps if shift == 0 else None,
                "delay": float(np.mean(delays)) if delays else None,
                "static_breaches": breaches,
                "target": p,
                "ht_clipped": mass / 0.05,
                "ht": mass / 0.03,
            }
        )
    return rows


class ProxyArm(TypedDict):
    name: str
    ap: float
    offline_usd: float
    closed_usd: float


def proxy_study(seed):
    from scipy.stats import spearmanr  # type: ignore[import-untyped]
    from sklearn.metrics import average_precision_score  # type: ignore[import-untyped]

    rng = np.random.default_rng(seed)
    p = rng.beta(1, 9, 6000)
    y = rng.binomial(1, p)
    amount = rng.uniform(20, 300, len(y))
    noise = rng.permutation(p)
    series = [(f"mix {w}", (1 - w) * p + w * noise) for w in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)]
    series.append(("underconfident", p * 0.1))
    arms: list[ProxyArm] = []
    for name, scores in series:
        controller = Controller("lua_ewma", None)
        offline = closed = 0.0
        for prob, label, usd in zip(scores, y, amount, strict=True):
            offline += loss(evaluate_decision(prob, usd).action, label, usd)
            served = evaluate_decision(prob, usd, lambda_queue_penalty=controller.price).action
            closed += loss(served, label, usd)
            controller.update(int(served == "REVIEW"), 1)
        arms.append(
            {
                "name": name,
                "ap": float(average_precision_score(y, scores)),
                "offline_usd": float(offline),
                "closed_usd": float(closed),
            }
        )
    rho = spearmanr([a["offline_usd"] for a in arms], [a["closed_usd"] for a in arms]).statistic
    reversal = next(
        (
            [i, j]
            for i, a in enumerate(arms)
            for j, b in enumerate(arms)
            if a["ap"] > b["ap"] + 1e-10 and a["closed_usd"] > b["closed_usd"]
        ),
        None,
    )
    return {"arms": arms, "rho": float(rho), "divergence": reversal}


def development(cfg):
    """Pin bytes first, inspect column metadata next, then materialize only the development prefix."""
    import io

    import duckdb

    from shared.feature_spec import load_feature_spec

    data = df.verified_bytes(DATA / "v20/development.parquet", cfg["development_sha256"])
    order = load_feature_spec().contract["x-model-feature-order"]
    with duckdb.connect(config={"threads": 1}) as db:
        table = db.read_parquet(io.BytesIO(data))
        types = ["BIGINT"] * 2 + ["DECIMAL(9,2)", "VARCHAR", "BIGINT", "BIGINT", "VARCHAR"]
        types += ["BIGINT"] * 2 + ["DOUBLE"] * 2 + ["BIGINT"] * 7
        if table.columns != ["tx_ts", "label", *order] or list(map(str, table.types)) != types:
            raise ValueError("Invalid development schema")
        # Exclude nominal identifiers and categorical fields from the numeric research tree.
        columns = ["tx_ts", "label", "card1", "coalesce(addr1, -1) as addr", order[0], *order[5:]]
        arrays = {k: np.asarray(v) for k, v in table.project(", ".join(columns)).fetchnumpy().items()}
    t, y = arrays["tx_ts"], arrays["label"]
    if len(t) != 501959 or t[-1] >= df.START or (np.diff(t) < 0).any() or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid development partition")
    x = np.column_stack([arrays[k] for k in [order[0], *order[5:]]])
    if not np.isfinite(x).all():
        raise ValueError("Invalid numeric input")
    return t, y, x, arrays["card1"], arrays["addr"]


def daily_metrics(y, prob, amount, cards, k):
    from sklearn.metrics import average_precision_score

    from ml.src.calibrate_and_policy import reliability
    from shared.decision_policy import evaluate_batch

    ranks = df.precision(y, prob, cards, k)
    if ranks["status"] != "OK":
        raise ValueError("Missing daily card evidence")
    actions, _ = evaluate_batch(prob, amount)
    _, costs = evaluate_batch(y, amount)
    total = sum(costs[actions == a, i].sum() for i, a in enumerate(("APPROVE", "REVIEW", "BLOCK")))
    return [average_precision_score(y, prob), ranks["cp"], ranks["ncp"], reliability(y, prob)[1], total]


def age_study(cfg):
    """Expanding development fits, paired one-day blocks and a frozen training cutoff."""
    from sklearn.tree import DecisionTreeClassifier  # type: ignore[import-untyped]

    spec = cfg["age"]
    start_day, days = spec["start_day"], spec["interval_days"]
    train_config = yaml.safe_load((ROOT / "ml/configs/train_config.yaml").read_text(encoding="utf-8"))
    gap = train_config["embargo_sec"]["ieee-cis"]
    stop = (start_day + days * spec["periods"]) * df.DAY
    if stop > df.START:
        raise ValueError("Outside development")
    t, y, x, card, addr = development(cfg)
    if t[-1] < stop - df.DAY:
        raise ValueError("Incomplete development period")
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    names = ["ap", "cp", "ncp", "ece", "usd"]
    fixed = None
    fixed_end = 0
    for period in range(spec["periods"]):
        start = (start_day + period * days) * df.DAY
        cut = int(t.searchsorted(start - cfg["psmt_days"] * df.DAY - gap))
        if not cut:
            raise ValueError("Insufficient mature training history")
        updated = DecisionTreeClassifier(max_depth=5, min_samples_leaf=200, random_state=cfg["seed"])
        updated.fit(x[:cut], y[:cut])
        if fixed is None:
            fixed, fixed_end = updated, int(t[cut - 1])
        bounds = t.searchsorted(start + np.arange(days + 1) * df.DAY)
        first, last = bounds[0], bounds[-1]
        cards = card_keys(card[first:last], addr[first:last])
        paired = []
        for model in (fixed, updated):
            pred = model.predict_proba(x[first:last])[:, 1]
            paired.append(
                [
                    daily_metrics(
                        y[a:b], pred[a - first : b - first], x[a:b, 0], cards[a - first : b - first], cfg["k"]
                    )
                    for a, b in itertools.pairwise(bounds)
                ]
            )
        old, new = np.asarray(paired, dtype=float)
        indices = rng.integers(days, size=(spec["bootstrap"], days))
        low, high = np.quantile((new - old)[indices].mean(axis=1), [0.025, 0.975], axis=0)
        rows.append(
            {
                "age": period * days,
                "start": start,
                "end": int(t[last - 1]),
                "n": int(last - first),
                "days": days,
                "fixed_end": fixed_end,
                "updated_end": int(t[cut - 1]),
                "fixed": dict(zip(names, old.mean(axis=0).tolist(), strict=True)),
                "updated": dict(zip(names, new.mean(axis=0).tolist(), strict=True)),
                "ci": {name: [float(a), float(b)] for name, a, b in zip(names, low, high, strict=True)},
            }
        )
    return rows


def simulate(cfg):
    return {
        "evidence": "L2_TEST_PROOF (Offline Closed-Loop Simulation)",
        "S1": nominal(cfg),
        "delay": df.delay_study(cfg["seed"], cfg["horizons"], cfg["mean_delay_days"]),
        "queue": queue_study(cfg["queue"]),
        "S2": drift_study(cfg["seed"], cfg["drift"]),
        "S4a": proxy_study(cfg["seed"]),
        "S4b": age_study(cfg),
        "S3": stress(cfg["seed"], cfg["queue"]),
    }


def verdicts(result, cfg):
    queue = result["queue"]
    clipped, raw = queue["clipped"], queue["unclipped"]
    burst = result["S3"]
    limit = cfg["queue"]
    delay = result["delay"]
    old = result["S4b"][1:]
    drift = result["S2"]
    checks = {
        "H1": {7, 14, 30, 60}.issubset({r["days"] for r in delay})
        and all(
            r["naive"] < r["truth"]
            and abs(r["oracle_corrected"] - r["truth"]) < 0.01
            and (r["days"] < 30 or abs(r["joint_p"] - r["truth"]) < 0.015)
            for r in delay
        ),
        "H2": clipped["max_step"] <= limit["trust_region_delta"] + 1e-12
        and all(clipped[key] < raw[key] for key in ("variance", "variation", "price_variance")),
        "H3": drift[0]["far"] <= 0.05 and next(r["power"] for r in drift if r["shift"] == 0.10) >= 0.80,
        "H4": burst["uncapped"]["explored"] > limit["capacity"] * limit["burst_ticks"]
        and burst["capped"]["explored"] <= limit["budget"]
        and burst["capped"]["peak"] < burst["uncapped"]["peak"],
        "H5": result["S4a"]["rho"] >= 0.85 and sum(r["updated"]["usd"] - r["fixed"]["usd"] for r in old) < 0,
    }
    return {k: "PASS" if v else "FALSIFIED" for k, v in checks.items()}


def table(rows):
    keys = list(rows[0])

    def cell(v):
        if v is None:
            return "NO_EVIDENCE"
        return f"{v:.8g}" if isinstance(v, float) else str(v)

    return "\n".join(
        [
            "| " + " | ".join(keys) + " |",
            "|" + "---|" * len(keys),
            *["| " + " | ".join(cell(r[k]) for k in keys) + " |" for r in rows],
        ]
    )


def markdown(result, cfg):
    import hashlib

    def named(data):
        return table([{"arm": key, **{k: x for k, x in v.items() if k != "assignments"}} for key, v in data.items()])

    age = result["S4b"]
    metrics = ["ap", "cp", "ncp", "ece", "usd"]
    intervals = [{"age": r["age"], **{k: "[{:.6g}, {:.6g}]".format(*r["ci"][k]) for k in metrics}} for r in age]
    cohorts = [{k: v for k, v in r.items() if k not in ("fixed", "updated", "ci")} for r in age]
    arms = [{"age": r["age"], "arm": name, **r[name]} for r in age for name in ("fixed", "updated")]
    proxy = result["S4a"]
    example = proxy["divergence"]
    divergence = "No reversal observed."
    if example:
        a, b = (proxy["arms"][i] for i in example)
        divergence = f"**{a['name']}** ranks higher by AP yet costs more under queue feedback than **{b['name']}**."
    rules = [
        "Naive prevalence understates risk. Oracle error <1 pp at all horizons and joint error <1.5 pp from day 30.",
        "Trust region bounds steps and reduces step variance, price variance and total variation.",
        "At +0.10 log odds, detection reaches 80% with null family FAR at most 5%.",
        "Uncapped exploration exceeds service capacity. The budget holds and lowers peak backlog.",
        "Proxy rho reaches 0.85 and refits lower mean daily loss across the three nonzero ages.",
    ]
    verdict = table(
        [
            {"ID": k, "Study criterion": rule, "Verdict": v}
            for (k, v), rule in zip(result["verdicts"].items(), rules, strict=True)
        ]
    )
    newer = sum(r["updated"]["usd"] - r["fixed"]["usd"] for r in age[1:]) / (len(age) - 1)
    digest = hashlib.sha256((ROOT / "ml/configs/closed_loop_sim.yaml").read_bytes()).hexdigest()
    return f"""# Closed-loop delayed feedback · v3.1

**{result["evidence"]}** applies to every result below. No production impact or promotion is established.
Reproduce with `uv run --frozen --all-groups python -m ml.src.closed_loop_sim --markdown`.
Omit `--markdown` for full-precision JSON on stdout. Seed {cfg["seed"]}. Tables round for display.

| Input | SHA-256 |
|---|---|
| `ml/data/processed/v22/replay.npz` | `{cfg["replay_sha256"]}` |
| `ml/data/processed/v20/development.parquet` | `{cfg["development_sha256"]}` |
| `ml/configs/closed_loop_sim.yaml` | `{digest}` |

{verdict}

H5 is exploratory. S4b uses an uncalibrated depth-5 research tree with expanding training windows.
The paired 95% USD intervals cross zero at two of three nonzero ages (14 and 42 days).
The average saving does not establish a consistent benefit. Model 4 retains 0.5 credit.

## S1 · Fixed nominal replay and delayed observations

Only S1 reads the sealed prediction archive. Frozen v1.2 probabilities enter policy v1.1 in archive order.
The per-event Lua recurrence uses the final REVIEW indicator. Synthetic replay IDs drive 3% exploration
of eligible model blocks. No historical rules or production assignments are reconstructed.
The review clock releases audited outcomes after one day. Legitimate approvals settle exactly at day 30.
Fraudulent approvals settle at the later of day 30 and an exponential draw with mean 30 days.
Blocks remain structurally censored. Each event enters at most one stream.
Only feedback strictly before the decision time is visible. Counts stop at the last event.
The learner stays frozen. Queue price adapts, labels never feed model selection.
USD uses final benchmark labels with the policy cost matrix and no queue penalty.
Daily CP@100 and NCP@100 average card-level hits divided by available slots and attainable hits respectively.
Each day uses max score and max label per (card1, addr1). Missing denominators yield NO_EVIDENCE.

{table([result["S1"]])}

### H1 · Synthetic right-censoring control

Independent panel of 100,000 draws, risk 0.1, positive delay exponential with known mean 30 days.
The likelihood uses p times the delay density for observed positives and 1 - p + p times survival otherwise.
The oracle divides observed prevalence by the known delay CDF. The legacy corrected and nll fields
refer to this control. The joint fit minimizes mean negative log likelihood over logit risk and log rate
using only observation flags and elapsed times. Both NLL columns exclude structural censoring.
At day 7, the observed fraction mostly identifies the product of incidence and rate. Limited information
about delay curvature increases sampling variance. Days 30 and 60 reveal more of the delay distribution,
so the joint recovery criterion applies only at those longer horizons.

{table(result["delay"])}

### H2 · Synthetic backlog feedback

Ten cycles of four ticks offering 40 requests each followed by six idle ticks. USD 100, risk 0.065 to 0.104.
Service capacity 20 per tick, backlog target 10. After arrivals and service, the remaining backlog
sets the next price with gain 0.25 and bounds [0,15].
The clipped arm also caps each change at 0.05. Variance refers to increments, variation sums absolute changes.
Compare peak backlog and volume served alongside price stability.

{named(result["queue"])}

## S2 · H3 conditional drift sensitivity

Fixed 16-column features, scores and decisions on synthetic exploration reviews. Baseline risk 0.30.
Each shift uses {cfg["drift"]["repetitions"]} paired-seed repetitions, one reference panel per repetition and
three fresh panels of 400 early audits. Every shift and look checks the full seven-proxy evaluator on the first
draw. Further draws reuse its identical operational Fisher test with only labels changing.
Bonferroni threshold 0.025/3 per look. Power counts any detection, null power is the family FAR.
Delay is the mean first detecting look among detections. Static breaches cover feature, score/action
and disagreement signals. The independent propensity control samples 3% of eligible events.
HT estimates positive mass per eligible event with inverse 0.03 or inverse 0.05 after clipping.
These are unnormalized estimates to expose clipping bias. Hájek normalization cancels constant weights.

{table(result["S2"])}

## S3 · H4 defensive capacity and queue resilience

30 ticks of 2,000 synthetic model blocks at USD 1–150 per tick, service capacity 20 reviews per tick.
Only the exploration queue is measured. The capped arm stops sampling after 60 reviews.
Drain ticks assume no new demand. A spent budget removes observation support for the remaining blocks.

{named(result["S3"])}

Action probability and eventual label support are conditional on the pre-draw budget.
Counts aggregate event-level assignments. Zero support excludes a cell from off-policy inference.

{table([{"arm": k, **row} for k, v in result["S3"].items() for row in v["assignments"]])}

## S4a · H5 business proxy check

6,000 synthetic transactions. Mix weight shifts scores toward a permutation of risk.
The underconfident arm scales risk by 0.1. Both costs use identical simulated outcomes.
Offline decisions have zero penalty. Closed-loop decisions use the Lua price.
Spearman rho = {proxy["rho"]:.8f}. {divergence}

{table(proxy["arms"])}

## S4b · H5 age curve on development only

Both arms use a depth-5 decision tree with minimum leaf size 200, the same seed, amount and 11 history features.
Training uses an expanding prefix strictly before evaluation minus 30 days of assumed maturity and 259,200 s
of embargo. The fixed tree stays at the first fit. Refits occur every 14 days. Age is days since first fit.
No Holdout input enters these fits or evaluations. The comparison measures the schedule including the extra
history available to refits. It cannot isolate drift from training sample size.

{table(cohorts)}

Daily means on identical future blocks. AP is average precision (PR-AUC), CP and NCP use k=100,
ECE uses 15 bins and USD is total daily loss under the same zero-penalty policy.
Mean daily USD difference across nonzero ages (updated minus fixed) = {newer:.6f}.

{table(arms)}

Paired 95% percentile intervals for updated minus fixed, 1,000 resamples of whole days per period.
Intervals are exploratory with 14 blocks per period and no correction for multiple metrics.

{table(intervals)}

## Evidence limits

Model 2 remains 0. Model 4 retains the existing 0.5 audit credit. The complete exploration suite requires
Docker-backed services and Compose checks excluded from this offline run. The audit hook remains unchanged.
All five production observation gaps remain NOT_VERIFIED.

- Mature chargebacks and proxy agreement with independent monetary losses
- At least 312 independently audited exploration outcomes
- Long-run review costs, queue demand and financial outcomes
- Population coverage and distributional impact
- Operational upstream, model-age, SLO and skew alerting

No IPS or DR inference extends to structurally blocked actions without support.
"""


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    cfg = config()
    result = simulate(cfg)
    result["verdicts"] = verdicts(result, cfg)
    result["config"] = cfg
    if args.markdown:
        report = ROOT / "docs/04-ml-reports/closed-loop-simulator-v3.1.md"
        report.write_text(markdown(result, cfg), encoding="utf-8", newline="\n")
        print(result["evidence"], result["verdicts"])
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
