"""Offline IVAP assignment and review capacity protection in event time."""

import hashlib
import hmac
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import yaml
from pydantic import SecretStr
from sklearn.tree import DecisionTreeClassifier  # type: ignore[import-untyped]

from backend.app.core.config import Settings
from backend.app.ml.portable import IntervalMap
from ml.src import delayed_feedback as df
from ml.src.closed_loop_sim import Controller, development
from ml.src.venn_abers import fit
from shared.decision_policy import effective_breakpoints, evaluate_batch
from shared.feature_spec import ROOT


def config():
    return yaml.safe_load((ROOT / "ml/configs/contextual_study.yaml").read_text(encoding="utf-8"))


def calibrate(scores, labels) -> IntervalMap:
    return fit(scores, labels, split="validation")


def active_boundary(amount, queue_price):
    _, br, direct = effective_breakpoints(amount, lambda_queue_penalty=queue_price)
    # BLOCK must dominate both competitors. The higher crossover binds.
    return max(br, direct)


def contextual_propensity(p0, p1, probability, amount, queue_price, cfg):
    low, high = cfg["e_min"], cfg["e_max"]
    if not (0 <= p0 <= p1 <= 1 and 0 <= probability <= 1 and 0.005 <= low <= high <= 0.05):
        raise ValueError("Invalid bounds or probability")
    distance = abs(probability - active_boundary(amount, queue_price))
    width = p1 - p0
    priority = 0.5 * (width / (0.02 + width) + math.exp(-distance / 0.10))
    return min(high, low + (high - low) * priority)


@dataclass(frozen=True)
class Event:
    event_id: str
    event_time: int
    card_uid: str
    cents: int
    raw: str = "BLOCK"
    source: str = "model"
    p0: float = 0.7
    p1: float = 0.9
    probability: float = 0.8
    queue_price: float = 0.0


@dataclass(frozen=True)
class Assignment:
    decision: str
    is_explored: bool
    eligible: bool
    e_proposal: float
    e_effective: float
    p_action: float
    p_observe: float


class BudgetState:
    """Single ordered replay. Receipts survive tumbling window boundaries."""

    def __init__(self, cfg, *, capped=True):
        self.cfg = cfg
        self.limits = cfg["budget"]
        if self.limits["fail_closed"] is not True or self.limits["window_sec"] <= 0:
            raise ValueError("A fail-closed window is required")
        self.capped = capped
        self.settings = Settings.model_construct(
            exploration_rate=0.03,
            exploration_max_amount=150.0,
            exploration_salt=SecretStr(f"offline-study-{cfg['seed']}"),
        )
        self.key = self.settings.exploration_salt.get_secret_value().encode("utf-8")
        self.receipts: dict[str, tuple[Event, Assignment]] = {}
        self.entities: Counter[str] = Counter()
        self.last = -1
        self.count = self.cents = 0

    def assign(self, event: Event) -> Assignment:
        previous = self.receipts.get(event.event_id)
        if previous:
            if previous[0] != event:
                raise ValueError("Conflicting replay")
            return previous[1]
        if (
            not event.event_id
            or not event.card_uid
            or type(event.cents) is not int
            or event.cents < 0
            or type(event.event_time) is not int
            or event.event_time < max(0, self.last)
            or event.raw not in ("APPROVE", "BLOCK", "REVIEW")
        ):
            raise ValueError("Invalid or out-of-order event")
        limits = self.limits
        window = limits["window_sec"]
        eligible = event.raw == "BLOCK" and event.source == "model" and event.cents <= 15000
        proposal = (
            contextual_propensity(event.p0, event.p1, event.probability, event.cents / 100, event.queue_price, self.cfg)
            if eligible
            else 0.0
        )
        if event.event_time // window != self.last // window:
            self.count = self.cents = 0
            self.entities.clear()
        self.last = event.event_time
        available = not self.capped or (
            self.count < limits["hourly_count"]
            and self.cents + event.cents <= limits["hourly_exposure_cents"]
            and self.entities[event.card_uid] < limits["per_entity_count"]
        )
        rate = proposal if available else 0.0
        digest = hmac.new(self.key, event.event_id.encode("utf-8"), hashlib.sha256).digest()
        chosen = int.from_bytes(digest[:8], "big") / (1 << 64) < rate
        if chosen:
            self.count += 1
            self.cents += event.cents
            self.entities[event.card_uid] += 1
        result = Assignment(
            "REVIEW" if chosen else event.raw,
            chosen,
            eligible,
            proposal,
            rate,
            rate if chosen else 1 - rate,
            rate if event.raw == "BLOCK" else 1.0,
        )
        self.receipts[event.event_id] = (event, result)
        return result


def capacity_study(cfg):
    """One defensive burst. Compare the same 20,000 synthetic offers and retries."""
    result = {}
    for name, capped in (("static", False), ("capped", True)):
        state = BudgetState({**cfg, "e_min": 0.03, "e_max": 0.03}, capped=capped)
        q = Controller("backlog_trust_region", 0.05)
        peak = duplicates = breaches = drain = 0
        for tick in range(20):
            start = state.count
            for i in range(1000):
                event = Event(f"{tick}-{i}", tick, str(i % 40), 100 + (i * 127) % 14901)
                choice = state.assign(event)
                before = state.count, state.cents, state.entities[event.card_uid]
                same = state.assign(event)
                duplicates += int(
                    choice != same or before != (state.count, state.cents, state.entities[event.card_uid])
                )
                limits = state.limits
                breaches += int(
                    state.count > limits["hourly_count"]
                    or state.cents > limits["hourly_exposure_cents"]
                    or state.entities[event.card_uid] > limits["per_entity_count"]
                )
            q.update(state.count - start, 10)
            peak = max(peak, q.backlog)
            if q.backlog + q.served != state.count:
                raise ValueError("Queue accounting mismatch")
        while q.backlog:
            q.update(0, 10)
            drain += 1
        result[name] = {
            "count": state.count,
            "cents": state.cents,
            "entity_max": max(state.entities.values(), default=0),
            "peak": peak,
            "drain_ticks": drain,
            "final": q.backlog,
            "served": q.served,
            "duplicates": duplicates,
            "breaches": breaches,
        }
    return result


def efficiency_study(cfg):
    """Compare equal review quotas. HT variance uses only the common supported prefix."""
    rng = np.random.default_rng(cfg["seed"])
    cal = rng.random(3000)
    ivap = calibrate(cal, rng.binomial(1, cal))
    boundary = active_boundary(50, 0)
    lo, hi = ivap.bounds(rng.uniform(boundary, 1, 10000))
    probabilities = hi / (1 + hi - lo)
    blocked = probabilities >= boundary
    scores, lo, hi = probabilities[blocked], lo[blocked], hi[blocked]
    info = (scores - boundary <= 0.05).astype(float)
    result = {}
    rates: dict[str, np.ndarray] = {}
    for name, policy in (("static", {**cfg, "e_min": 0.03, "e_max": 0.03}), ("contextual", cfg)):
        state = BudgetState(policy)
        choices = [
            state.assign(Event(str(i), i // 10, str(i), 5000, p0=lo[i], p1=hi[i], probability=p))
            for i, p in enumerate(scores)
        ]
        selected = np.array([a.is_explored for a in choices])
        rates[name] = np.array([a.p_observe for a in choices])
        w = 1 / rates[name][selected]
        result[name] = {
            "reviews": state.count,
            "cents": state.cents,
            "yield": float(info[selected].mean()),
            "ess": float(w.sum() ** 2 / (w @ w)),
        }
    common = (rates["static"] > 0) & (rates["contextual"] > 0)
    for name, rate in rates.items():
        # Predictable variance of the HT mean on the realized common prefix.
        result[name]["variance"] = float(np.mean(info[common] ** 2 * (1 / rate[common] - 1)) / common.sum())
        result[name]["common"] = int(common.sum())
    return result


def reference_model(t, y, x, cfg):
    """Historical base and calibration panels become available before generation zero."""
    train, cal = cfg["base_train_days"], cfg["calibration_days"]
    if (
        train[1] * df.DAY + cfg["embargo_sec"] > cal[0] * df.DAY
        or (cal[1] + cfg["psmt_days"]) * df.DAY + cfg["embargo_sec"] > cfg["generation_windows_days"][0][0] * df.DAY
        or cal[1] >= cfg["canary_days"][0]
    ):
        raise ValueError("Invalid calibration schedule")
    base = (t >= train[0] * df.DAY) & (t < train[1] * df.DAY)
    valid = (t >= cal[0] * df.DAY) & (t < cal[1] * df.DAY)
    model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=200, class_weight=None, random_state=cfg["seed"])
    model.fit(x[base], y[base])
    return model, calibrate(model.predict_proba(x[valid])[:, 1], y[valid])


def eligibility_probe(cfg):
    t, y, x, _, _ = development(cfg)
    model, mapping = reference_model(t, y, x, cfg)
    mask = np.zeros(len(t), dtype=bool)
    for a, b in cfg["generation_windows_days"]:
        if b > cfg["canary_days"][0]:
            raise ValueError("Canary overlap")
        mask |= (t >= a * df.DAY) & (t < b * df.DAY)
    amounts = x[mask, 0]
    p0, p1 = mapping.bounds(model.predict_proba(x[mask])[:, 1])
    actions, _ = evaluate_batch(p1 / (1 + p1 - p0), amounts)
    count = int(np.sum((actions == "BLOCK") & (amounts <= 150)))
    return {"events": len(actions), "eligible": count, "status": "NO_EVIDENCE" if count < 312 else "OK"}
