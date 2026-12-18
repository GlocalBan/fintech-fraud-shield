"""Train-only discovery and defensive invariance checks for offline graph models."""

import json
import sys

import numpy as np
import pytest

from ml.src import causal_graph_mixup as mix
from ml.src import delayed_feedback as df
from ml.src import streaming_entity_graph as graph


@pytest.fixture(scope="module")
def panels():
    cfg = graph.config()
    return cfg, mix.synthetic_panels(cfg, per_day=80)


def test_discovery_and_mixup(panels):
    cfg, (train, envs) = panels
    before = mix.fit_environment_discovery(train.x, train.y, cfg)
    protected = train.x.copy()
    labels = train.y.copy()
    original = envs["clean_env"].x.copy()
    shifted = envs["shifted_env"].x.copy()
    assert before.stable and before.environment
    assert set(before.stable).isdisjoint(before.environment)
    assert sorted(before.stable + before.environment) == list(range(len(graph.COLUMNS)))
    for j in range(2):
        x, y = mix.apply_causal_mixup(train.x, train.y, before, cfg, np.random.default_rng(42))
        assert np.any(x[:, before.environment] != train.x[:, before.environment])
        np.testing.assert_array_equal(x[:, before.stable], train.x[:, before.stable])
        np.testing.assert_array_equal(y, labels)
        if j == 0:
            first = x.copy()
        else:
            np.testing.assert_array_equal(first, x)
    np.testing.assert_array_equal(train.x, protected)
    np.testing.assert_array_equal(train.y, labels)
    np.testing.assert_array_equal(envs["clean_env"].x, original)
    np.testing.assert_array_equal(envs["shifted_env"].x, shifted)
    with pytest.raises(ValueError):
        mix.apply_causal_mixup(original, envs["clean_env"].y, before, cfg, np.random.default_rng(42))
    with pytest.raises(ValueError):
        mix.fit_environment_discovery(train.x, np.zeros(len(train.y)), cfg)


def test_no_future_fit(panels):
    cfg, (train, envs) = panels
    baseline = mix.fit_environment_discovery(train.x, train.y, cfg)
    # Independently reconstruct the concatenated timeline and mutate the entire evaluation suffix.
    future = envs["clean_env"]
    x = np.vstack([train.x, future.x])
    y = np.r_[train.y, future.y]
    t = np.r_[train.t, future.t]
    x[t >= 122 * df.DAY] = 1e6
    y[t >= 122 * df.DAY] ^= 1
    mask = t < 42 * df.DAY
    assert mix.fit_environment_discovery(x[mask], y[mask], cfg) == baseline
    with pytest.raises(ValueError):
        mix.compare(future, envs, cfg, 20)


def test_paired_environments(panels):
    cfg, (train, envs) = panels
    a, b = envs["clean_env"], envs["shifted_env"]
    np.testing.assert_array_equal(a.y, b.y)
    np.testing.assert_array_equal(a.t, b.t)
    np.testing.assert_array_equal(a.x[:, 0], b.x[:, 0])
    assert a.x[:, -2:].mean() < b.x[:, -2:].mean()
    assert a.x[:, graph.COLUMNS.index("degree_week")].mean() < b.x[:, graph.COLUMNS.index("degree_week")].mean()
    result = mix.compare(train, envs, cfg, cfg["study"]["test_repetitions"])
    assert set(result["arms"]) == {"pfl_1hop", "graph_2hop_vanilla", "graph_2hop_hub_capped", "graph_2hop_causal_mixup"}
    for arm, rows in result["arms"].items():
        for name in envs:
            r = rows[name]
            assert 0 <= r["pr_auc"] <= 1 and 0 <= r["ece"] <= 1 and r["usd"] > 0
            assert r["ci"][0] <= r["ci"][1]
            if arm == "pfl_1hop":
                assert r["ci"] == [0, 0]
        assert rows["worst"]["usd"] == max(rows[k]["usd"] for k in envs)
        assert rows["worst"]["ci"][0] <= rows["worst"]["ci"][1]
    assert result["arms"]["pfl_1hop"]["worst"]["ci"] == [0, 0]
    json.dumps(result, allow_nan=False)
    assert "torch" not in sys.modules


def test_worst_reselected_per_draw():
    # Each environment wins one day. Resampling paired days must redo the maximum.
    candidate = np.array([[10.0, 0.0], [0.0, 10.0]])
    baseline = np.full((2, 2), 4.0)
    draws = np.array([[0, 0], [0, 1], [1, 1]])
    np.testing.assert_array_equal(mix.worst_deltas(candidate, baseline, draws), [12.0, 2.0, 12.0])


def test_real_email_ablation_smoke(monkeypatch):
    cfg = graph.config()
    monkeypatch.setattr(df, "load_archive", lambda *a: pytest.fail("Forbidden archive"))
    frame = graph.load_development_graph_frame(cfg)
    days = frame.tx_ts // df.DAY
    subset = frame.loc[(days < 42) | (days >= 122)].groupby(days, sort=False).head(75)
    monkeypatch.setattr(graph, "load_development_graph_frame", lambda _: subset)
    result = mix.development_study(cfg)
    assert result["device_branch_status"] == "NOT_VERIFIED"
    assert result["train"] == 41 * 75 and result["eval"] == 15 * 75
    assert result["graph"]["email_events"] > 0
    assert result["graph"]["device_events"] == 0
    assert all(row["development"]["usd"] > 0 for row in result["arms"].values())
    assert "torch" not in sys.modules
