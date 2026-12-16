import json

import pytest
import test_scoring_acid_and_locks as scoring
from sqlalchemy import text

from backend.app.ml.serving import Estimate

stack = scoring.stack
live = scoring.live


@pytest.mark.asyncio
async def test_interval_replay_and_escalation(live, monkeypatch):
    client, state = live
    first = await scoring.post(client, "certainty")
    second = await scoring.post(client, "certainty")
    assert first.status_code == second.status_code == 200
    assert first.content == second.content
    width = float(first.headers["X-Fraud-Uncertainty-Width"])
    assert width > 0 and float(second.headers["X-Fraud-Uncertainty-Width"]) == width
    assert "venn_abers_width" not in first.json()
    p = Estimate(0.005 / 1.005)
    p.lower, p.upper = 0.0, 0.005
    monkeypatch.setattr(state.registry, "use_va", True)
    monkeypatch.setattr(state.registry, "delta", 0.001)
    monkeypatch.setattr(state.registry, "predict", lambda role, x: p)
    result = await scoring.post(client, "escalate", 500)
    assert result.json()["decision"] == "REVIEW"
    async with state.db.session() as session:
        audit = await session.scalar(
            text("SELECT payload->'_policy' FROM scoring_outbox WHERE transaction_id=:id"),
            {"id": result.json()["transaction_id"]},
        )
    assert audit["venn_abers_p0"] == 0 and audit["venn_abers_p1"] == audit["venn_abers_width"] == 0.005
    assert audit["uncertainty_escalated"] and audit["model_action"] == "APPROVE"


@pytest.mark.asyncio
async def test_saturated_device_preserves_model_input(live):
    client, state = live
    async with state.db.transaction() as session:
        await session.execute(
            text("""INSERT INTO transactions (id,external_tx_id,idempotency_key,card_uid,device_id,
                tx_timestamp,amount,features)
            SELECT gen_random_uuid(),'old-'||i,'prior-'||i,'card-'||i,'shared',
                '2026-12-01T10:59:00Z'::timestamptz,10,CAST(:features AS jsonb)
            FROM generate_series(1,501) i"""),
            {"features": json.dumps({"TransactionAmt": 10, "ProductCD": "W", "card1": 1})},
        )

    async def seed():
        for i in range(1, 502):
            await state.store.lookup(
                card_uid=f"card-{i}", external_tx_id=f"old-{i}", amount=10, tx_ts=1796122740, device_id="shared"
            )

    await state.store.io.run(seed())
    response = await client.post(
        "/v1/scoring", json={**scoring.body("new"), "device_id": "shared"}, headers={"Idempotency-Key": "new"}
    )
    assert response.status_code == 200
    async with state.db.session() as session:
        v = await session.scalar(text("SELECT feature_vector FROM fraud_predictions"))
    assert v[9:12] == [501, 501, 501] and v[14] == 501
