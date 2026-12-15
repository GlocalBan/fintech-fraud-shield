import json

import numpy as np
import pytest

from shared.feature_spec import ROOT


def test_drift_under_hold():
    from ml.src.drift_monitor import compare

    meta = json.loads((ROOT / "ml/artifacts/metadata.json").read_text(encoding="utf-8"))
    x = np.ones((100, 12))
    x[:, 0] = np.arange(100)
    x[:, 5] = np.arange(100) % 5
    scores = np.linspace(0, 0.4, 100)
    result = compare(meta, x, x, scores, scores + 0.5)
    assert result["non_gating_while_hold"] is True
    assert result["score_ks"] == pytest.approx(1)
    assert result["amount_psi"] == pytest.approx(0)
    assert max(result["velocity_ks"].values()) == 0
    assert result["cold_start_delta"]["card_tx_count_1h"] == 0
    assert len(result["missing_delta"]) == 12
    current = x.copy()
    current[:25, 3] = -1
    current[:10, 4] = np.nan
    current[:, 5] += 10
    current[:, 0] += 1000
    result = compare(meta, x, current, scores, scores)
    assert result["missing_delta"]["addr1"] == 0.25
    assert result["missing_delta"]["P_emaildomain"] == 0.1
    assert result["velocity_ks"]["card_tx_count_1h"] == 1
    assert result["cold_start_delta"]["card_tx_count_1h"] == pytest.approx(-0.2)
    assert result["amount_psi"] > 0
    for bad in (x[:, :-1], x[:0]):
        with pytest.raises(ValueError):
            compare(meta, x, bad, scores, scores)
    with pytest.raises(ValueError):
        compare({**meta, "schema_hash": "0" * 64}, x, x, scores, scores)
