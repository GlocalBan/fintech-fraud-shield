"""Final production pair, selective authorization and as-of monitoring."""

from datetime import UTC, datetime, timedelta

import httpx
import numpy as np
import pytest
import test_scoring_acid_and_locks as scoring
from sqlalchemy import text

from backend.app.core.config import Settings
from backend.app.main import create_app
from shared.feature_spec import SCHEMA_HASH

stack = scoring.stack


def test_selective_feedback():
    from ml.src.label_maturity import Observation, build_dataset

    ref = datetime(2026, 12, 1, tzinfo=UTC)
    time = ref - timedelta(days=35)
    observations = []
    # The higher-risk stratum has 40 frauds per 100 but only 1 in 5 is observed.
    for group, limit, p, positives in (("high", 20, 0.2, 40), ("low", 100, 1.0, 10)):
        for i in range(100):
            kept = i < limit
            fraud = i % 10 < positives // 10
            observations.append(
                Observation(
                    group + str(i),
                    time,
                    fraud if kept else None,
                    ref if kept else None,
                    decision=("REVIEW" if group == "high" else "APPROVE") if kept else "BLOCK",
                    propensity=p,
                )
            )
    for mode in ("strict_cohort", "inverse_maturity_weighted", "selective_ips"):
        batch = build_dataset(observations, ref, mode=mode)
        assert len(batch.samples) == 120 and batch.quarantined == 80
        assert not any(s.transaction_id == "high70" for s in batch.samples)
        assert batch.prevalence == pytest.approx(0.25 if mode == "selective_ips" else 0.15)
    assert sum(s.weight for s in batch.samples) == pytest.approx(120)
    extreme = [Observation(str(i), time, bool(i), ref, propensity=p) for i, p in enumerate((0.001, 1.0))]
    clipped = build_dataset(extreme, ref, mode="selective_ips")
    assert max(s.weight for s in clipped.samples) <= 20
    assert clipped.samples[0].weight / clipped.samples[1].weight == pytest.approx(20)
    for bad in (None, 0, -1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            build_dataset([Observation("bad", time, True, ref, propensity=bad)], ref, mode="selective_ips")


def test_realized_windows():
    from ml.src.drift_monitor import calibration_leg, response_study

    labels = np.tile([0, 0, 0, 1, 0, 1, 1, 1], 20)
    usd = np.full(len(labels), 550.0)
    p = np.tile([0.2] * 4 + [0.4] * 4, 20)
    t = np.arange(len(p))
    assert calibration_leg(labels, p, usd)["alert"]
    assert not calibration_leg(labels, np.full(len(p), 0.5), usd)["alert"]
    assert calibration_leg(labels, p, usd * 0.01)["bias"] is None
    assert calibration_leg(labels, p, usd * 0.01)["alert"] is None
    records = response_study(t, labels, p, usd, t)
    assert len(records) == 3 and all(r["fit_end"] < r["test_start"] for r in records)
    altered = labels.copy()
    altered[40:80] = 1 - labels[40:80]
    assert records[0]["curve"] == response_study(t, altered, p, usd, np.where(t < 40, t, t + 1000))[0]["curve"]
    assert not response_study(t, labels, p, usd, t + 1000)
    with pytest.raises(ValueError):
        response_study(t[::-1], labels, p, usd, t)


@pytest.mark.asyncio
async def test_release_same_snapshot(stack, monkeypatch):
    settings = stack.model_copy(update={"model_artifacts_dir": Settings().model_artifacts_dir})
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://release") as client,
    ):
        assert (await client.get("/readyz")).status_code == 200
        registry = app.state.registry
        assert [len(registry.members[r].order) for r in ("champion", "challenger")] == [12, 16]
        rows = {}
        original = registry.predict

        def record(role, row):
            rows[role] = row
            return original(role, row)

        monkeypatch.setattr(registry, "predict", record)
        r = await scoring.post(client, "pair")
        await app.state.shadow.queue.join()
        assert r.status_code == 200 and r.json()["schema_hash"] == SCHEMA_HASH
        assert r.json()["model_version"].startswith("v1.2.0-DualONNX-")
        row = rows["champion"]
        assert row is rows["challenger"] and row.shape == (1, 16)
        assert r.json()["calibrated_prob"] == registry.members["champion"].predict("champion", row[:, :12])
        async with app.state.db.session() as session:
            shadow, prob, snapshot = (
                await session.execute(
                    text("""
            SELECT s.model_version,s.calibrated_prob,f.feature_vector
            FROM shadow_predictions s JOIN fraud_predictions f USING(transaction_id)
            """)
                )
            ).one()
        assert shadow.startswith("v2.2.0-TriONNX-")
        assert prob == registry.members["challenger"].predict("champion", row)
        assert snapshot == row[0].tolist()
