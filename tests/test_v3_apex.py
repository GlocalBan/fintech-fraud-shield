import numpy as np
import pytest

from ml.src.v3_apex.features_v3 import COLUMNS, DAY, GROUPS, PRIOR, START, Event, features

T = 90 * DAY


def event(ts, **changes):
    return Event(ts, ts, 0, 1250, "W", 1234, 45, "example.com", "device")._replace(**changes)


def row(events):
    x, _ = features(events)
    assert x.dtype == np.float32 and x.shape == (len(events), 28)
    assert np.isfinite(x).all()
    return dict(zip(COLUMNS, x[-1], strict=True))


def test_triple_boundary():
    events = [
        event(T - 62 * DAY),
        event(T - 60 * DAY, label=1),
        event(T - 30 * DAY),
        event(T - 29 * DAY),
        event(T - 1),
        event(T),
        event(T + 1),
    ]
    x, _ = features(events)
    assert list(map(len, GROUPS.values())) == [12, 6, 4, 4, 2]
    for i in (6, 3, 4, 0):
        mutated = events.copy()
        mutated[i] = events[i]._replace(label=1, cents=99999 if i == 6 else 1250)
        y, _ = features(mutated)
        diff = abs(x[5] - y[5]).max()
        print("mutated offset", events[i].ts - T, "max_abs_diff", float(diff))
        assert diff == 0.0
    for rate in x[5, -2:]:
        assert rate == pytest.approx((1 + 10 * PRIOR) / 12)


def test_maturity_inclusive_edges_and_persistent_keys():
    events = [
        event(T - 60 * DAY - 1, label=1),
        event(T - 60 * DAY, label=1, card1=555),
        event(T - 30 * DAY, addr=22),
        event(T - 30 * DAY + 1, label=1),
        event(T),
    ]
    r = row(events)
    assert r["matured_addr_fraud_rate_30d_60d"] == pytest.approx((1 + PRIOR * 10) / 11)
    assert r["matured_card1_fraud_rate_30d_60d"] == pytest.approx(PRIOR * 10 / 11)


def test_returning_card():
    for events in ([event(T)], [event(T - 30 * DAY - 1, product="H"), event(T)]):
        r = row(events)
        assert r["is_novel_card_product"] == r["is_novel_card_addr"] == 0
    r = row([event(T - 30 * DAY, product="H"), event(T)])
    assert r["is_novel_card_product"] == 1 and r["is_novel_card_addr"] == 0


@pytest.mark.parametrize("missing", [None, ""])
def test_missing_entities(missing):
    r = row(
        [
            event(T - 1, device=missing, card1=999, addr=None, email=None),
            event(T, device=missing, addr=None, email=None),
        ]
    )
    assert r["valid_device_distinct_cards_24h"] == r["device_distinct_cards_24h"] == 0
    assert r["device_tx_count_1h"] == r["device_tx_count_24h"] == 0
    assert r["email_product_tx_24h"] == r["card_addr_tx_24h"] == 0
    assert r["matured_addr_fraud_rate_30d_60d"] == pytest.approx(PRIOR)


def test_ties_and_eviction():
    events = [
        event(T - DAY - 1, card1=444),
        event(T - DAY),
        event(T - 3600),
        event(T - 1, card1=777),
        event(T),
        event(T, tx_id=T + 1),
    ]
    r = row(events)
    assert r["card_tx_count_1h"] == 1 and r["card_tx_count_24h"] == 2
    assert r["card_amount_sum_1h"] == 12.5 and r["card_amount_sum_24h"] == 25
    assert r["device_tx_count_1h"] == 2 and r["device_tx_count_24h"] == 3
    assert r["device_distinct_cards_24h"] == r["valid_device_distinct_cards_24h"] == 2
    assert r["card_product_distinct_24h"] == 1 and r["email_product_tx_24h"] == 3
    assert r["velocity_accel_1h_vs_24h"] == pytest.approx(1 / (2 / 24 + 0.1))
    assert r["log_secs_since_last_card_tx"] == pytest.approx(np.log1p(3600))
    x, _ = features(events)
    np.testing.assert_array_equal(x[-2], x[-1])


def test_rolling_amount():
    r = row(
        [
            event(T - 30 * DAY - 1, cents=90000),
            event(T - 30 * DAY, cents=1000),
            event(T - 1, cents=2000),
            event(T, cents=2525),
        ]
    )
    assert r["amt_ratio_card_30d"] == pytest.approx(25.25 / 15)
    assert r["amt_zscore_card_30d"] == pytest.approx((25.25 - 15) / 5)
    assert r["amt_ratio_last_tx"] == pytest.approx(25.25 / 20)
    assert r["amt_decimal_cents"] == 0.25 and r["is_round_amt"] == 0
    assert r["amt_log1p"] == pytest.approx(np.log1p(25.25))


def test_invalid_time():
    for events in ([event(START)], [event(T), event(T - 1)]):
        with pytest.raises(ValueError):
            features(events)


def test_novelty_key_scope():
    r = row([event(T - 1, addr=22, product="H"), event(T)])
    assert r["is_novel_card_addr"] == 1
    assert r["is_novel_card_product"] == 0
    assert r["card_tx_count_1h"] == 0
    assert r["amt_ratio_card_30d"] == 0
    assert r["is_round_amt"] == 0


def test_distinct_expiration_and_null_guards():
    events = [
        event(T - DAY - 1, product="H", card1=777),
        event(T - DAY, product="H"),
        event(T - 2, product="W"),
        event(T - 1, addr=22),
        event(T),
    ]
    r = row(events)
    assert r["device_distinct_cards_24h"] == 2
    assert r["valid_device_distinct_cards_24h"] == 1
    assert r["card_product_distinct_24h"] == 2
    assert r["card_addr_tx_24h"] == 2
    assert r["email_product_tx_24h"] == 1


def test_expanding_folds():
    from ml.src.v3_apex.prune_v3 import GAP, folds

    times = np.repeat(np.arange(1, 121) * DAY, 3)
    cuts = list(folds(times))
    assert len(cuts) == 5
    previous = 0
    for train, cal, check in cuts:
        assert len(train) > previous and train[0] == 0
        previous = len(train)
        assert times[train[-1]] + GAP < times[cal[0]]
        assert times[cal[-1]] + GAP < times[check[0]]
        for window in (train, cal, check):
            assert window[0] % 3 == 0 and len(window) % 3 == 0
    assert len(set(np.concatenate([c for _, _, c in cuts]))) == sum(len(c) for _, _, c in cuts)
    for bad in (times[::-1], np.append(times, START), times[:9]):
        with pytest.raises(ValueError):
            list(folds(bad))


def test_majority_and_risk():
    from ml.src.v3_apex.prune_v3 import summary

    base = [10000.0] * 5
    assert summary(base, None)["verdict"] == "BASE"
    assert summary([9000.0] * 5, base)["verdict"] == "KEEP"
    assert summary([9001.0] * 5, base)["verdict"] == "DROP"
    assert summary([1000.0] * 3 + [10000.0] * 2, base)["verdict"] == "DROP"
    scores = [6000.0] * 4 + [11000.0]
    result = summary(scores, base)
    assert result["wins"] == 4 and result["verdict"] == "KEEP"
    assert result["risk"] == pytest.approx(np.mean(scores) + 0.5 * np.std(scores))


def test_fold_vocabulary_and_realized_cost():
    from ml.src.v3_apex.prune_v3 import realized, recode

    ids = np.array([0, 1, -1, 2, 0], dtype=np.float32)
    assert recode(ids, {"Z": 0, "A": 1, "B": 2}, 3).tolist() == [1, 0, -1, -1, 1]
    p = np.array([0.0, 0.1, 0.1, 1.0])
    y = np.array([1, 0, 1, 0])
    # Missed fraud, legitimate review, reviewed fraud (ops + 20% exposure), legitimate block.
    assert realized(p, y, np.full(4, 100.0)) == pytest.approx(100 + 5 + 24 + 25)


def test_apex_causality():
    from ml.src.v3_apex.features_v3 import apex

    events = [event(T + i) for i in (-62 * DAY, -30 * DAY, -29 * DAY, -1, 0, 0, 1)]
    events[4] = event(T, raw=12.345, addr=99)
    x = apex(events)
    assert x.shape == (7, 6)
    assert x[4, 0] == 1 and x[4, 2] == 2
    assert x[4, 3] == pytest.approx(12.345 / 12.5)
    assert x[5, 3] == x[5, 5] == 1 and x[5, 4] == 0
    for i in (0, 2, 3, 6):
        copy = events.copy()
        copy[i] = events[i]._replace(label=1, raw=999 if i == 6 else None)
        assert abs(apex(copy)[4:6] - x[4:6]).max() == 0.0
    np.testing.assert_array_equal(apex([event(T, raw=12), event(T, raw=12.91)])[:, :3], [[0, 0, 0], [0, 91, 1]])


def test_prefit():
    from ml.src.v3_apex.encoders_v3 import fit_encode
    from ml.src.v3_apex.tabm_model import bins

    x = np.random.default_rng(42).normal(size=(2400, 15)).astype("f")
    x[:, 1:5] = np.arange(len(x))[:, None] % 5
    x[:, 6] = 1
    x[::5, 7] = np.nan
    y = (np.arange(len(x)) % 3 == 0).astype(int)
    t = np.arange(len(y)) // 2

    def fit(labels):
        tab, a = fit_encode(x, labels, t, 1800)
        return tab, a, bins(a[:1800, 1:5], labels[:1800], "PLE"), bins(a[:1800, 1:5], labels[:1800], "PBLD")

    tab, a, b, c = fit(y)
    y[1800:] = 1 - y[1800:]
    tab2, d, e, f = fit(y)
    assert tab == tab2 and np.nanmax(abs(a - d)) == 0
    for orig, new in ((b, e), (c, f)):
        for u, v in zip(orig, new, strict=True):
            assert abs(u - v).max() == 0
    y[100:] = 1 - y[100:]
    _, changed = fit_encode(x, y, t, 1800)
    np.testing.assert_array_equal(a[:100], changed[:100])


def test_tail_locks():
    from ml.src.v3_apex.calibrate_v3 import fit_map

    y = np.tile([1, 0], 100)
    z = np.zeros(len(y))
    a = np.full(len(y), 1000.0)
    assert fit_map("Isotonic", z, y, a)["tail"] == 0
    assert fit_map("Platt+TailHinge", z, y, a * 0.5)["tail"] == 0
    assert fit_map("Beta+TailHinge", z[:98], y[:98], a[:98])["tail"] == 0
    fit = fit_map("Platt+TailHinge", z, y, a * np.where(y, 2, 1))
    assert 0 < fit["tail"] <= 0.35 and fit["alpha"] >= 10


def test_bundle_smoke(tmp_path):
    import ast
    from inspect import getsource

    from ml.src.v3_apex import runtime_bundle
    from ml.src.v3_apex.export_v3 import smoke

    allowed = {"numpy", "onnxruntime", "math", "pathlib", "json"}
    for node in ast.walk(ast.parse(getsource(runtime_bundle))):
        if isinstance(node, ast.Import):
            assert all(name.name in allowed for name in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module in allowed
    result = smoke(tmp_path)
    print(result)
    assert result["rows"] == 200 and result["heads"] == 32 and result["seconds"] <= 5
    assert max(result["errors"].values()) < 1e-5
    assert result["onnx_bytes"] <= 8000000 and result["neural_bytes"] < 600000
    assert result["p95_ms"] <= 2.5


def test_sweep_and_budget():
    from ml.src.v3_apex.train_v3_apex import eligible, median_iter, sweep_grid

    grid = sweep_grid()
    assert [len(v) for v in grid.values()] == [12, 4, 4]
    for family in grid.values():
        assert {p["colsample_bytree"] for p in family} == {0.5, 0.7}
    assert eligible([1000] * 5, [700] * 3 + [700] * 2, 4, 8000000)
    assert not eligible([1000] * 5, [0, 0, 1100, 1100, 1100], 4, 8000000)
    assert not eligible([1000] * 5, [0] * 5, 5, 7000000)
    assert not eligible([1000] * 5, [0] * 5, 4, 8000001)
    assert median_iter([999, 605, 608]) == 606


def test_refit_split():
    from ml.src.v3_apex.train_v3_apex import fresh

    times = np.repeat(np.arange(200) * DAY, 2)
    tr, cal = fresh(times, 72 * 3600)
    assert times[tr[-1]] + 72 * 3600 < times[cal[0]] and len(cal) == 40
    assert cal[-1] == len(times) - 1


def test_locked_inputs(tmp_path):
    from ml.src.v3_apex.select_v3 import digest, verify_lock

    fake = {"artifacts": {}, "sources": {}, "start": START}
    seal = digest(fake)
    fake["validation_lock_sha256"] = seal
    import json

    (tmp_path / "validation_lock.json").write_text(json.dumps(fake), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        verify_lock(tmp_path)
    (tmp_path / "one_pass.receipt").write_text("stale", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_lock(tmp_path)
    (tmp_path / "one_pass.receipt").write_text(seal, encoding="utf-8")
    assert verify_lock(tmp_path)["start"] == START
    fake["start"] += 1
    (tmp_path / "validation_lock.json").write_text(json.dumps(fake), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_lock(tmp_path)


def test_daily_blocks():
    from ml.src.v3_apex.evaluate_v3_apex import daily_ci

    t = np.array([1, 1, DAY, DAY + 1])
    assert daily_ci(t, np.array([1.0, 2.0, 2.0, 1.0])) == [6.0, 6.0]
    assert daily_ci(t, np.array([-3.0, 0.0, 0.0, 3.0])) == [-6.0, 6.0]


def test_promotion_requires_all_gates():
    from ml.src.v3_apex.evaluate_v3_apex import promotion

    ok = [240000.0, "PROMOTE_READY", 3, 0.201642, 9e-6, 8000000, 2.5, 0.0]
    assert promotion(*ok) == "RECOMMEND_V3_PROMOTION"
    for i, v in enumerate([242039.768, "KEEP_CHAMPION", 2, 0.201641, 1e-5, 8000001, 2.51, 0.01]):
        bad = ok.copy()
        bad[i] = v
        assert promotion(*bad) == "HOLD_V3_RESEARCH"
