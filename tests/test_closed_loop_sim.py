"""Deterministic offline checks. No live services or Holdout access."""

import hashlib
import io
from unittest.mock import Mock

import numpy as np
import pytest

from ml.src import delayed_feedback as df


def test_causal_feedback():
    def replay(future):
        clock = df.Feedback(30)
        actions = []
        for i, (t, y, p) in enumerate([(1, 1, 0.1), (1, 0, 0.1), (2, 1, 0.1), future]):
            clock.advance(t)
            actions.append((clock.decide(p, 100, 0), clock.counts.copy()))
            clock.submit(i, t, y, "REVIEW", 0)
        return actions

    a = replay((3, 1, 0.8))
    b = replay((3, 0, 0.01))
    assert a[:3] == b[:3] and a[0] == a[1]
    assert a[2][1] == {"early": 2, "mature": 0, "blocked": 0}
    assert a[-1][0] != b[-1][0]


def test_dual_clock_and_structural_censoring():
    clock = df.Feedback(30)
    clock.advance(0)
    for i, (action, delay) in enumerate([("REVIEW", 1), ("APPROVE", 2), ("BLOCK", 0), ("REVIEW", 31)]):
        clock.submit(i, 0, 1, action, delay * df.DAY)
    with pytest.raises(ValueError):
        clock.submit(1, 0, 0, "REVIEW", 1)
    assert clock.advance(30 * df.DAY) == [0]
    assert clock.advance(30 * df.DAY + 1) == [1]
    assert clock.advance(60 * df.DAY) == [3]
    assert clock.advance(90 * df.DAY) == []
    assert clock.counts == {"early": 1, "mature": 2, "blocked": 1}
    with pytest.raises(ValueError):
        clock.advance(0)


def test_right_censoring():
    for p in (1e-12, 1 - 1e-12):
        nll = df.chapelle_nll(p, [True, False], [5, 1e6], 0.2)
        assert np.isfinite(nll).all()
        assert nll == pytest.approx([-np.log(p * 0.2) + 1, -np.log1p(-p)])
    rows = df.delay_study(42, [7, 14, 30, 60], 30, 30000)
    assert [r["days"] for r in rows] == [7, 14, 30, 60]
    assert all(r["naive"] < r["truth"] and abs(r["corrected"] - r["truth"]) < 0.01 for r in rows)
    assert np.all(np.diff([r["naive"] for r in rows]) > 0)


def test_joint_censored_fit():
    rows = df.delay_study(42, [7, 14, 30, 60], 30, 30000)
    for row in rows:
        assert row["oracle_corrected"] == row["corrected"]
        assert row["joint_nll"] <= row["nll"] + 1e-8
        if row["days"] >= 30:
            assert abs(row["joint_p"] - row["truth"]) < 0.015
            assert abs(row["joint_mean_days"] - 30) < 6


@pytest.mark.parametrize("invalid", [2, np.nan])
def test_invalid_observation(invalid):
    with pytest.raises(ValueError):
        df.chapelle_nll(0.2, [0, invalid], [1, 2], 0.1)


def test_negative_card_scores():
    assert df.precision([0, 1, 0], [-4.0, -1.0, -2.0], [0, 1, 1], 1)["cp"] == 1


def test_daily_card_precision():
    from ml.src.evaluate_policy_v1_1 import precision_at

    cards = np.repeat(np.arange(120), 2)
    y = (np.arange(240) % 7 == 0).astype(int)
    p = cards % 11 / 11
    assert df.precision(y, p, cards, 100)["cp"] == precision_at(y, p, cards)
    assert df.precision([], [], [], 3)["status"] == "NO_EVIDENCE"
    assert df.precision([0], [0.2], [1], 2)["ncp"] is None
    daily = df.daily_precision([0, 1, df.DAY], [1, 0, 0], [0.1, 0.9, 0.8], [3, 3, 3], 2)
    assert daily[0]["cp"] == daily[0]["ncp"] == 1
    assert daily[1]["cp"] == 0 and daily[1]["status"] == "NO_EVIDENCE"


def test_archive_rejection():
    path = Mock()
    data = {k: np.ones(2, dtype=v) for k, v in df.TYPES.items()}
    for issue in ("digest", "length", "time", "key"):
        bad = dict(data, time=np.array([df.START, df.START + 1], dtype=np.int64))
        if issue == "length":
            bad["card"] = data["card"][:1]
        if issue == "time":
            bad["time"] = bad["time"][::-1]
        if issue == "key":
            del bad["label"]
        buffer = io.BytesIO()
        np.savez(buffer, **bad)
        path.read_bytes.return_value = buffer.getvalue()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(ValueError, match=issue):
            df.load_archive(path, "bad" if issue == "digest" else digest)


def test_lua_parity():
    from ml.src.closed_loop_sim import Controller

    controller = Controller(mode="lua_ewma", trust_region_delta=None)
    ewma = price = 0.0
    for review in [1] * 200 + [0, 1, 0] * 50 + [0] * 400:
        ewma = 0.9 * ewma + 0.1 * review
        price = min(15.0, max(0.0, price + 0.25 * (ewma - 0.20)))
        controller.update(review, 1)
        assert abs(controller.price - price) < 1e-6
        assert abs(controller.ewma - ewma) < 1e-6


def test_backlog_trust_region():
    from ml.src.closed_loop_sim import Controller, config, queue_study

    q = Controller("backlog_trust_region", 0.05, target=10)
    q.update(100, 20)
    assert q.price == 0.05 and q.backlog == 80
    for a in [40, 20, 0, 0, 0, 0, 0, 0, 0]:
        before, price = q.backlog, q.price
        q.update(a, 20)
        assert q.backlog == max(0, before + a - 20)
        assert abs(q.price - price) <= 0.05 + 1e-12
        assert 0 <= q.price <= 15
    assert q.served == 160 and q.backlog == 0
    with pytest.raises(ValueError):
        q.update(1, 0)
    result = queue_study(config()["queue"])
    assert result["clipped"]["variance"] < result["unclipped"]["variance"]
    assert result["clipped"]["variation"] < result["unclipped"]["variation"]


def test_custom_lua_limits():
    from ml.src.closed_loop_sim import Controller

    q = Controller("lua_ewma", None, review_target=0.06, price_cap=0.02)
    q.update(1, 1)
    assert q.price == pytest.approx(0.01)
    q.update(1, 1)
    assert q.price == 0.02


def test_exploration_and_budget():
    from backend.app.services.exploration import evaluate_exploration
    from ml.src.closed_loop_sim import Exploration, config, stress

    arm = Exploration(42, None)
    for i in range(1000):
        key = str(i)
        choice = arm.assign(key, 150, "BLOCK", "model")
        assert choice[:3] == evaluate_exploration(key, 150, "BLOCK", "model", arm.settings)
        assert choice.observation == 0.03
    assert 0 < arm.used < 100
    assert arm.assign("rule", 5, "BLOCK", "rule") == ("BLOCK", False, 1, 0)
    assert arm.assign("large", 151, "BLOCK", "model") == ("BLOCK", False, 1, 0)
    assert arm.assign("ok", 30, "APPROVE", "model") == ("APPROVE", False, 1, 1)
    limited = Exploration(42, 1)
    for i in range(1000):
        limited.assign(str(i), 100, "BLOCK", "model")
    assert limited.used == 1
    assert limited.assign("spent", 10, "BLOCK", "model") == ("BLOCK", False, 1, 0)
    params = dict(config()["queue"], burst_ticks=5)
    result = stress(42, params)
    assert stress(42, params) == result
    assert result["uncapped"]["peak"] > result["capped"]["peak"]
    assert result["capped"]["explored"] == params["budget"] < result["uncapped"]["explored"]
    for arm in result.values():
        assert arm["explored"] == arm["served"] + arm["remaining"]
        assert sum(item["count"] for item in arm["assignments"]) == 10000
    assert result["capped"]["assignments"][-1]["p_observe"] == 0
    assert result["capped"]["assignments"][-1]["p_action"] == 1


def test_nominal_replay_accounting(monkeypatch):
    from ml.src.closed_loop_sim import config, nominal

    fake = {
        "time": np.array([0, 0, df.DAY, 31 * df.DAY]),
        "label": np.array([1, 1, 0, 0]),
        "amount": np.array([100, 500, 100, 100]),
        "card": np.arange(4),
        "addr": np.zeros(4),
        "v12": np.array([0.1, 0.99, 0.01, 0.01]),
    }
    monkeypatch.setattr(df, "load_archive", lambda *args: fake)
    result = nominal(config())
    assert result["early"] == result["early_positive"] == 1
    assert result["blocked"] == 1 and result["pending"] == 2
    assert result["early"] + result["blocked"] + result["pending"] + result["mature"] == result["n"]
    assert result["mature"] == 0
    fake["time"][-1] += 1
    rng = Mock()
    rng.exponential.return_value = 90 * df.DAY
    monkeypatch.setattr(np.random, "default_rng", lambda seed: rng)
    settled = nominal(config())
    assert settled["mature"] == 1 and settled["mature_positive"] == 0
    rng.exponential.assert_not_called()


def test_verdict_thresholds():
    from ml.src.closed_loop_sim import config, verdicts

    result = {
        "queue": {"clipped": {"max_step": 1}, "unclipped": {}},
        "S3": {"uncapped": {"explored": 0}},
        "delay": [
            {"days": day, "naive": 0.05, "truth": 0.1, "corrected": 0.1, "oracle_corrected": 0.1, "joint_p": 0.12}
            for day in (7, 14, 30, 60)
        ],
        "S2": [{"far": 0.1}],
        "S4a": {"rho": 0.849},
        "S4b": [{}, {"updated": {"usd": 1}, "fixed": {"usd": 2}}],
    }
    assert verdicts(result, config())["H5"] == "FALSIFIED"
    assert verdicts(result, config())["H1"] == "FALSIFIED"
    result["S4a"]["rho"] = 0.85
    for row in result["delay"][2:]:
        row["joint_p"] = 0.1
    assert verdicts(result, config())["H5"] == "PASS"
    assert verdicts(result, config())["H1"] == "PASS"


def test_conditional_drift_and_support():
    from ml.src.closed_loop_sim import config, drift_study

    spec = dict(config()["drift"], repetitions=4)
    rows = drift_study(42, spec)
    assert [r["shift"] for r in rows] == [0, 0.05, 0.10, 0.20, 0.40]
    assert rows[0]["far"] == rows[0]["power"]
    for row in rows:
        assert row["static_breaches"] == 0
        assert 0 <= row["power"] <= 1
        assert row["delay"] is None or 1 <= row["delay"] <= spec["looks"]
        assert row["ht_clipped"] == pytest.approx(0.6 * row["ht"])
        assert row["ht"] > 0


def test_business_proxy_divergence():
    from ml.src.closed_loop_sim import proxy_study

    result = proxy_study(42)
    assert 0.5 < result["rho"] <= 1.0
    assert result["divergence"]
    a, b = (result["arms"][i] for i in result["divergence"])
    assert a["ap"] > b["ap"] and a["closed_usd"] > b["closed_usd"]
    assert all(row["offline_usd"] > 0 and row["closed_usd"] > 0 for row in result["arms"])


def test_model_age_paired_blocks(monkeypatch):
    from ml.src.closed_loop_sim import age_study, config

    def reject_holdout(*args):
        pytest.fail("No prediction archive access for model age")

    monkeypatch.setattr(df, "load_archive", reject_holdout)
    cfg = config()
    cfg["age"].update(periods=2, bootstrap=20)
    rows = age_study(cfg)
    assert len(rows) == 2
    assert rows[0]["fixed"] == rows[0]["updated"]
    assert rows[1]["updated_end"] > rows[1]["fixed_end"] == rows[0]["fixed_end"]
    for row in rows:
        assert row["updated_end"] + 33 * df.DAY < row["start"] <= row["end"] < df.START
        assert row["n"] > 0 and row["days"] == 14
        for name in ("ap", "cp", "ncp", "ece", "usd"):
            assert np.isfinite([row["fixed"][name], row["updated"][name]]).all()
            lo, hi = row["ci"][name]
            assert lo <= hi
            if row is rows[0]:
                assert lo == hi == 0
    cfg["age"]["start_day"] = 150
    with pytest.raises(ValueError, match="development"):
        age_study(cfg)


def test_audit_boundaries():
    from scripts.ml_test_score_audit import audit

    report = audit()
    assert len(report["production_observation_gap"]) == 5
    assert set(report["production_observation_gap"].values()) == {"NOT_VERIFIED"}
    assert next(r["score"] for r in report["tests"] if r["id"] == "Model 2") == 0
    stripped = audit(exclude={"docs/04-ml-reports/closed-loop-simulator-v3.1.md"})
    assert next(r["score"] for r in stripped["tests"] if r["id"] == "Model 4") == 0.5
