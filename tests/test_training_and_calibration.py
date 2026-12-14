import numpy as np
import pytest

from ml.src.calibrate_and_policy import calibrate, cost, optimize, reliability
from ml.src.train_benchmark import check_split, encode, feature_order, split_indices


@pytest.mark.parametrize(("dataset", "gap"), [("ieee-cis", 259200), ("ulb", 3600)])
def test_purged(dataset, gap):
    ts = np.repeat(np.arange(1000) * (150 if dataset == "ulb" else 15000), 2)
    y = np.arange(len(ts)) % 2
    a, b, c = split_indices(dataset, ts, y)
    assert all(y[p].sum() > 0 for p in (a, b, c))
    assert ts[a].max() + gap <= ts[b].min()
    assert ts[b].max() + gap <= ts[c].min()
    assert len(b) > 200 and len(c) == 300
    with pytest.raises(ValueError):
        check_split(dataset, ts, y, (np.append(a, b[0]), b, c))
    with pytest.raises(ValueError):
        check_split(dataset, ts, y, (a, np.append(b, c[0] - 1), c))
    with pytest.raises(ValueError):
        split_indices(dataset, ts, np.zeros_like(y))


def test_calibration_guard():
    p = np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95])
    y = np.array([0, 0, 0, 1, 1, 1])
    for invalid in ("train", "test"):
        with pytest.raises(ValueError):
            calibrate(p, y, split=invalid)
    cal, scores = calibrate(p, y, split="validation")
    assert set(scores) == {"isotonic", "sigmoid"}
    assert reliability(y, cal.predict(p)) == pytest.approx((0.0, 0.0))
    assert reliability(np.array([0, 1]), np.array([0.25, 0.75])) == pytest.approx((0.0625, 0.25))


def test_cost_policy():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.01, 0.02, 0.02, 0.15, 0.25, 0.96])
    amount = np.full(6, 100.0)
    r, b = optimize(y, p, amount)
    assert 0 < r < b < 1
    assert cost(y, p, amount, r, b).sum() == 0 < cost(y, p, amount, 0.5, 0.5).sum()
    assert cost(np.array([1, 0, 0]), np.array([0.01, 0.4, 0.9]), amount[:3], 0.2, 0.8).tolist() == [100, 5, 25]


def test_contract_projection():
    import pandas as pd

    order = feature_order()
    assert len(order) == 12 and "card_amt_mean_7d" not in order
    frame = pd.DataFrame(
        [
            {**dict.fromkeys(order, 0), "ProductCD": "W", "P_emaildomain": "a"},
            {**dict.fromkeys(order, 0), "ProductCD": "C", "P_emaildomain": "b", "addr1": None},
        ]
    )
    x, mapping = encode(frame, np.array([0]))
    assert x.shape == (2, 12) and x.dtype == np.float32
    assert "b" not in mapping["P_emaildomain"] and x[1, 4] == -1 and x[1, 3] == -1


def test_cost_matches_exhaustive_search_on_ties():
    p = np.array([0.0, 0.02, 0.02, 0.04, 0.4, 0.4, 0.75, 1.0, 1.0])
    y = np.array([1, 0, 1, 0, 1, 0, 1, 1, 0])
    amount = np.array([10.0, 5.0, 5.0, 10.0, 50.0, 20.0, 100.0, 10.0, 1.0])
    candidates = [0.01, 0.03, 0.1, 0.5, 0.8, 0.9]
    best = min(cost(y, p, amount, r, b).sum() for r in candidates for b in candidates if r < b)
    assert cost(y, p, amount, *optimize(y, p, amount)).sum() == best


def test_reject_schema_order_drift(monkeypatch):
    from ml.src.train_benchmark import CONFIG

    monkeypatch.setitem(CONFIG, "MODEL_FEATURE_ORDER", list(reversed(feature_order())))
    with pytest.raises(ValueError, match="order"):
        feature_order()


def test_paired_bootstrap_preserves_identity(tmp_path, monkeypatch):
    import ml.src.train_benchmark as train

    monkeypatch.setattr(train, "DATA", tmp_path)
    y = np.tile([0, 1, 0, 0], 250)
    for arm in ("Logistic", "Twin"):
        np.savez(tmp_path / f"{arm}.npz", raw=y * 0.6 + 0.2, loss=1 - y)
    assert train.bootstrap(y, "Twin") == [[0.0, 0.0], [0.0, 0.0]]
