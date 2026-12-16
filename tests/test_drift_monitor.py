import json

import numpy as np
import pytest

from shared.feature_spec import ROOT


def test_drift_under_hold():
    from ml.src.drift_monitor import compare

    meta = json.loads((ROOT / "ml/artifacts/v20/metadata.json").read_text(encoding="utf-8"))
    meta["promotion_status"] = "HOLD_MODEL_PROMOTION"
    x = np.ones((100, 16))
    x[:, 0] = np.arange(100)
    x[:, 5] = np.arange(100) % 5
    scores = np.linspace(0, 0.4, 100)
    result = compare(meta, x, x, scores, scores + 0.5)
    assert result["non_gating_while_hold"] is True
    promoted = compare({**meta, "promotion_status": "PROMOTE_CHAMPION"}, x, x, scores, scores)
    assert promoted["non_gating_while_hold"] is False
    assert result["score_ks"] == pytest.approx(1)
    assert result["amount_psi"] == pytest.approx(0)
    assert max(result["velocity_ks"].values()) == 0
    assert result["cold_start_delta"]["card_tx_count_1h"] == 0
    assert len(result["missing_delta"]) == 16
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


@pytest.mark.parametrize("holdout", [False, True])
def test_amount_identity(holdout):
    from ml.src.drift_monitor import amount_metrics

    if holdout:
        with np.load(ROOT / "ml/data/processed/v20/serving_samples.npz") as f:
            x = f["test"][:, 0]
        assert len(x) == 88581 and x.dtype == np.float32
    else:
        x = np.full(100, 100.0, dtype=np.float32)
    psi, p = amount_metrics(x, x.astype(np.float64))
    print(f"identity n={len(x)} PSI={psi} p={p}")
    assert abs(psi) <= 1e-12
    assert p == 1.0


@pytest.mark.parametrize("bad", ["monetary_unit", "feature_order", "schema_hash", "dtype", "sha256", "cents"])
def test_reference_guard(tmp_path, bad):
    from ml.src.reference import load_reference, write_reference

    x = np.ones((10, 16), dtype=np.float32)
    write_reference(tmp_path, x)
    ref = load_reference(tmp_path)
    assert ref.dtype == np.float64
    np.testing.assert_array_equal(x, ref)
    path = tmp_path / "reference_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if bad == "cents":
        ref[:, 0] *= 100
        np.savez(tmp_path / "serving_samples.npz", test=ref)
    else:
        manifest[bad] = {
            "monetary_unit": "cents",
            "feature_order": manifest["feature_order"][::-1],
            "schema_hash": "0" * 64,
            "dtype": "float32",
            "sha256": "0" * 64,
        }[bad]
        path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="reference"):
        load_reference(tmp_path)
