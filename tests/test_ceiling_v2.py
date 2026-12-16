"""Validation isolation, Venn-Abers oracle, model packaging and frozen replay."""

import itertools
import json
from time import perf_counter_ns

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

from ml.src.train_benchmark import DATA
from shared.feature_spec import ROOT, SCHEMA_HASH


def test_ivap_matches_two_refits():
    from ml.src.venn_abers import fit

    rng = np.random.default_rng(7)
    x = rng.integers(0, 50, 500) / 50
    y = rng.integers(0, 2, len(x))
    with pytest.raises(ValueError):
        fit(x, y, split="holdout")
    with pytest.raises(ValueError):
        fit(x, np.zeros_like(y), split="validation")
    cal = fit(x, y, split="validation")
    for value in np.arange(101) / 100:
        expected = [IsotonicRegression().fit_transform(np.r_[x, value], np.r_[y, label])[-1] for label in [0, 1]]
        lo, hi = cal.interval(value)
        assert 0 <= lo <= hi / (1 - lo + hi) <= hi <= 1
        np.testing.assert_allclose([lo, hi], expected, rtol=0, atol=1e-6)
    times = []
    for value in rng.random(5000):
        start = perf_counter_ns()
        cal.interval(value)
        times.append((perf_counter_ns() - start) / 1e6)
    p95 = np.percentile(times, 95)
    print("lookup p95 ms", p95)
    assert p95 < 0.05


def test_review_escalation():
    from backend.app.ml.portable import escalate

    for a, w, expected in ((499.99, 0.2, "APPROVE"), (500, 0.1, "APPROVE"), (500, 0.1001, "REVIEW")):
        assert escalate("APPROVE", a, w, 0.1) == expected
    assert escalate("BLOCK", 600, 1, 0.1) == "BLOCK"
    assert escalate("REVIEW", 600, 1, 0.1) == "REVIEW"


def test_v2_release_evidence():
    from ml.src.evaluate_v2_0 import LOCK, RESULT, digest

    results = json.loads(RESULT.read_text(encoding="utf-8"))
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    assert results["lock_sha256"] == digest(LOCK)
    assert lock["schema_hash"] == SCHEMA_HASH
    for name, n in (("ieee-cis", 88581), ("ulb", 42724)):
        info = lock["selection"][name]
        assert len(info["finalists"]) == 6
        assert info["fit_end"] < info["check_start"] < info["check_end"] < info["test_start"]
        assert info["gpu"]["device"] == "cuda:0" and "4070" in info["gpu"]["gpu"]
        assert info["gpu"]["bytes"] < 500000 and info["gpu"]["max_abs_diff"] < 1e-5
        assert info["va_bytes"] < 50000
        assert results["holdout"][name]["n"] == n
        assert results["holdout"][name]["winner"] == info["chosen"]["name"]
        assert results["holdout"][name]["msprt"]["n"] == n
        assert results["holdout"][name]["max_abs_diff"] < 1e-5
    assert results["holdout"]["ieee-cis"]["attribution_error"] < 1e-5


def test_replay_v2():
    from ml.src.drift_monitor import amount_metrics
    from ml.src.reference import load_reference

    report = json.loads((DATA / "drift_v20.json").read_text(encoding="utf-8"))
    assert len(report) == 4 and sum(r["current_rows"] for r in report) == 88581
    assert all(a["end"] < b["start"] for a, b in itertools.pairwise(report))
    ref = load_reference(ROOT / "ml/artifacts/v20")
    assert ref.shape == (88581, 16)
    assert amount_metrics(ref[:, 0].astype(np.float32), ref[:, 0]) == (0.0, 1.0)
