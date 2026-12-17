"""Temporal feedback, continuous peeking and an isolated, admin-controlled registry."""

import json
import secrets
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import numpy as np
import pytest
import test_scoring_acid_and_locks as scoring
from pydantic import SecretStr
from sqlalchemy import text

from backend.app.workers.outbox_relay import relay_batch
from backend.app.workers.stream_consumer import persist
from shared.decision_policy import evaluate_decision

stack = scoring.stack
live = scoring.live
REF = datetime(2027, 1, 31, tzinfo=UTC)
DAY = timedelta(days=1)


def test_maturity_boundaries():
    from ml.src.label_maturity import Observation, build_dataset

    rows = [
        Observation("negative", REF - 30 * DAY, None, None),
        Observation("future-label", REF - 31 * DAY, True, REF + DAY),
        Observation("positive", REF - 35 * DAY, True, REF - 33 * DAY),
        Observation("blind", REF - 30 * DAY + timedelta(microseconds=1), None, None),
        Observation("early-negative", REF - 29 * DAY, False, REF),
        Observation("early", REF - 7 * DAY, True, REF),
        Observation("future", REF + DAY, None, None),
        Observation("pending", REF - 2 * DAY, True, REF + DAY),
    ]
    strict = build_dataset(rows, REF)
    assert [(s.transaction_id, s.label) for s in strict.samples] == [
        ("positive", 1),
        ("future-label", 0),
        ("negative", 0),
    ]
    weighted = build_dataset(rows[::-1], REF, mode="inverse_maturity_weighted")
    assert weighted == build_dataset(rows, REF, mode="inverse_maturity_weighted")
    assert {s.transaction_id for s in weighted.samples} == {"positive", "future-label", "negative", "early"}
    assert all(s.weight == 1 for s in weighted.samples if not s.label)
    assert all(0 < s.weight < 1 for s in weighted.samples if s.label and not s.early)
    assert all(s.label == 1 and s.weight > 0 for s in weighted.samples if s.early)
    assert weighted.prevalence == strict.prevalence
    assert [s.weight for s in weighted.samples if s.label] == [0.5, 0.5]
    unsupported = Observation("instant", REF, True, REF)
    no_prior = build_dataset([unsupported], REF, mode="inverse_maturity_weighted")
    assert not no_prior.samples and no_prior.quarantined == 1
    unseen = build_dataset([*rows, unsupported], REF, mode="inverse_maturity_weighted")
    assert unseen.prevalence == pytest.approx(strict.prevalence, abs=1e-15)
    assert any(s.transaction_id == "instant" and s.weight > 0 for s in unseen.samples)
    for invalid in (rows + rows[:1], [Observation("bad", REF, True, REF - DAY)]):
        with pytest.raises(ValueError):
            build_dataset(invalid, REF)
    with pytest.raises(ValueError):
        build_dataset(rows, REF.replace(tzinfo=None))
    with pytest.raises(ValueError):
        build_dataset(rows, REF, mode="naive")


def test_arrival_bias_and_loss():
    from ml.src.label_maturity import Observation, build_dataset

    # Eight of every hundred are fraudulent. The next independent cohort has the same composition.
    delays = [1, 5, 9, 13, 17, 21, 25, 30]
    rows = []
    for age in range(60):
        event_time = REF - age * DAY
        for i in range(100):
            observed = event_time + DAY * delays[i] if i < 8 else None
            rows.append(Observation(f"{age}-{i}", event_time, True if observed else None, observed))
    strict = build_dataset(rows, REF)
    weighted = build_dataset(rows, REF, mode="inverse_maturity_weighted")
    early = [s for s in weighted.samples if s.early]
    assert len(strict.samples) == 3000 and len(early) == sum(30 - d for d in delays)
    assert all(s.label == 1 for s in early)
    assert all(s.weight == 1 for s in weighted.samples if not s.label)
    assert all(0 < s.weight < 1 for s in weighted.samples if s.label and not s.early)
    assert strict.prevalence == pytest.approx(0.08)
    assert weighted.prevalence == pytest.approx(strict.prevalence, abs=1e-15, rel=0)
    assert sum(s.weight for s in weighted.samples if s.label) == pytest.approx(240, rel=1e-13)
    assert sum(s.weight for s in weighted.samples) == pytest.approx(3000, rel=1e-13)
    # The empirical delay CDF at 1 and 29 days is 1/8 and 7/8, respectively.
    assert max(s.weight for s in early) / min(s.weight for s in early) == pytest.approx(7)
    naive = sum(1 for r in rows if r.label_observed_at and r.label_observed_at <= REF) / len(rows)

    def realized(rate):
        key = evaluate_decision(rate, 100).action.lower()
        return sum(evaluate_decision(int(i % 100 < 8), 100).expected_losses[key] for i in range(1000))

    rates = (naive, strict.prevalence, weighted.prevalence)
    costs = list(map(realized, rates))
    assert naive < 0.08 and costs[0] > costs[1] == costs[2]
    print("naive/strict/weighted rates", rates, "loss USD", costs, "early positives", len(early))


def test_continuous_monitoring():
    from scipy.stats import t

    from ml.src.shadow_msprt import MSPRT

    rng = np.random.default_rng(20261215)
    for probability in (0.5, 0.65):
        hits = naive = 0
        for labels in rng.random((200, 1000)) < probability:
            trial = MSPRT(tau_sq=0.0025, min_samples=50)
            promoted = False
            for n in range(50, 1001, 50):
                for y in labels[n - 50 : n]:
                    # APPROVE vs REVIEW at $11.25 yields +$5 on fraud and -$5 otherwise.
                    trial.update("APPROVE", "REVIEW", int(y), 11.25)
                result = trial.result()
                assert result.n == n
                if result.verdict == "PROMOTE_READY":
                    assert result.lower_bound > 0 and result.p_value < 0.05
                    promoted = True
            hits += promoted
            sizes = np.arange(50, 1001, 50)
            sums = np.cumsum(2 * labels.astype(float) - 1)[sizes - 1]
            stat = sums * np.sqrt((sizes - 1) / np.maximum(sizes**2 - sums**2, 1))
            naive += int(np.any(stat > t.ppf(0.95, sizes - 1)))
        print(f"Pr(fraud)={probability} mSPRT={hits}/200 repeated-t={naive}/200, 20 looks")
        if probability == 0.5:
            assert hits <= 10 and naive > hits
        else:
            assert hits >= 190


def test_evidence_limits():
    from ml.src.shadow_msprt import MSPRT

    for bad in ({"tau_sq": 0}, {"alpha": 1}, {"min_samples": 0}, {"tau_sq": float("nan")}):
        with pytest.raises(ValueError):
            MSPRT(**bad)
    trial = MSPRT(min_samples=50)
    assert trial.result().verdict == "INSUFFICIENT_EVIDENCE"
    with pytest.raises(ValueError):
        trial.update("APPROVE", "REVIEW", 2, 100)
    for _ in range(50):
        trial.update("APPROVE", "APPROVE", 0, 20)
    assert trial.result().p_value == 1 and trial.result().verdict == "KEEP_CHAMPION"
    for _ in range(500):
        trial.update("REVIEW", "APPROVE", 1, 100)
    assert trial.result().p_value == 1 and trial.result().lower_bound < 0
    trial = MSPRT(min_samples=50)
    for _ in range(49):
        trial.update("APPROVE", "BLOCK", 1, 100)
    assert trial.result().verdict == "INSUFFICIENT_EVIDENCE"
    trial.update("APPROVE", "BLOCK", 1, 100)
    assert trial.result().verdict == "PROMOTE_READY"


@pytest.mark.asyncio
async def test_governance(live, monkeypatch):
    from ml.src.label_maturity import load_dataset
    from ml.src.shadow_msprt import evaluate_shadow

    client, state = live
    token = secrets.token_urlsafe(24)
    monkeypatch.setattr(state.settings, "admin_token", SecretStr(token))
    monkeypatch.setattr(state.registry, "predict", lambda role, row: 0.01 if role == "champion" else 0.1)
    for i in range(64):
        assert (await scoring.post(client, f"gov-{i}", 100)).status_code == 200
    await state.shadow.queue.join()
    await state.projection_batcher.flush()
    producer = AsyncMock()
    assert await relay_batch(state.db, producer, 100) == 64
    for call in producer.send_and_wait.call_args_list:
        await persist(state.db, json.loads(call.kwargs["value"]))
    async with state.db.transaction() as s:
        await s.execute(
            text("""UPDATE consumed_scoring_events AS c SET observed_label=true,
                label_observed_at=t.tx_timestamp+interval '3 days'
                FROM transactions AS t WHERE t.id=c.transaction_id""")
        )
    versions = (await client.get("/v1/models")).json()
    champion = next(v["model_version"] for v in versions if v["state"] == "CHAMPION")
    challenger = next(v["model_version"] for v in versions if v["state"] == "CHALLENGER")
    ref = max(REF, datetime.now(UTC) + DAY)
    batch = await load_dataset(state.db, ref)
    assert len(batch.samples) == 64 and all(len(s.features) == 16 for s in batch.samples)
    result = await evaluate_shadow(state.db, champion, challenger, ref, min_samples=50)
    assert result.n == 64 and result.lower_bound > 0 and result.verdict == "PROMOTE_READY"
    assert (await evaluate_shadow(state.db, champion, challenger, ref, psmt_days=50000)).n == 0
    assert (await client.get("/v1/models")).json() == versions
    url = f"/v1/models/{challenger}/promote"
    del client.headers["X-Admin-Token"]
    assert (await client.post(url)).status_code == 401
    assert (await client.get("/v1/models")).json() == versions
    response = await client.post(url, headers={"X-Admin-Token": token})
    assert response.status_code == 200 and response.json()["champion"]["model_version"] == challenger
    print("synthetic pair", result, "CHAMPION unchanged until authenticated POST")
