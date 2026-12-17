"""Bounded exploration and monitoring on isolated services and synthetic observations."""

import asyncio
import hashlib
import hmac
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
import test_scoring_acid_and_locks as scoring
from prometheus_client.parser import text_string_to_metric_families
from pydantic import SecretStr, ValidationError
from sqlalchemy import text

from backend.app.core.config import Settings
from backend.app.workers.outbox_relay import relay_batch
from shared.feature_spec import SCHEMA_HASH

stack = scoring.stack
live = scoring.live
SALT = "fixed-synthetic-fixture-2026"
PRIVATE = {
    "raw_decision",
    "is_explored",
    "logged_propensity",
    "exploration_policy_version",
    "_chronon_snapshot",
    "case_source",
}


def bucket(key):
    return int.from_bytes(hmac.new(SALT.encode(), key.encode(), hashlib.sha256).digest()[:8], "big") / 2**64


def test_hmac_exploration():
    from backend.app.services.exploration import evaluate_exploration

    settings = Settings(exploration_rate=0.03, exploration_salt=SALT)

    def decide(key, amount=150, raw="BLOCK", source="model"):
        return evaluate_exploration(key, amount, raw, source, settings)

    count = 0
    for i in range(5000):
        key = f"bounded-{i}"
        result = decide(key)
        assert result == decide(key)
        if bucket(key) < 0.03:
            assert result == ("REVIEW", True, 0.03)
            count += 1
        else:
            assert result == ("BLOCK", False, 0.97)
    assert abs(count / 5000 - 0.03) < 0.01
    key = next(str(i) for i in range(1000) if bucket(str(i)) < 0.03)
    assert decide(key, 150.01) == ("BLOCK", False, 1.0)
    assert decide(key, raw="REVIEW") == ("REVIEW", False, 1.0)
    assert decide(key, raw="APPROVE") == ("APPROVE", False, 1.0)
    settings.exploration_rate = 0.05
    for source in ("RULE_BLOCK", "denylist", "rule", "guard"):
        assert decide(key, source=source) == ("BLOCK", False, 1.0)
    settings.exploration_rate = 0
    assert decide(key) == ("BLOCK", False, 1.0)


def test_fail_closed_config(monkeypatch):
    monkeypatch.delenv("FRAUD_EXPLORATION_RATE", raising=False)
    assert Settings().exploration_rate == 0.0
    for rate, cap in [(0.06, 150), (-0.01, 10), (0.03, 150.01), (0, -1), (float("nan"), 150)]:
        with pytest.raises(ValidationError):
            Settings(exploration_rate=rate, exploration_max_amount=cap)
    for secret in ("", "short", " _" * 10, "changeme-in-production", "prefix-placeholder", "a" * 32):
        with pytest.raises(RuntimeError, match="EXPLORATION_SALT"):
            Settings(exploration_rate=0.03, exploration_salt=secret, require_admin_token=False).validate_release()


async def metrics(client):
    return {
        s.name: s.value for f in text_string_to_metric_families((await client.get("/metrics")).text) for s in f.samples
    }


@pytest.mark.asyncio
async def test_tx1_and_disagreement(live, monkeypatch):
    client, state = live
    monkeypatch.setattr(state.settings, "exploration_rate", 0.03)
    monkeypatch.setattr(state.settings, "exploration_salt", SecretStr(SALT))
    monkeypatch.setattr(state.registry, "predict", lambda role, row: 0.99 if role == "champion" else 0.001)

    def selected(prefix):
        return next(key for key in (f"{prefix}-{i}" for i in range(1000)) if bucket(key) < 0.03)

    candidate, blocked = selected("probe"), selected("other")
    retained = next(str(i) for i in range(1000) if bucket(str(i)) >= 0.03)
    scopes = []
    caller = asyncio.current_task()
    transaction = state.db.transaction

    @asynccontextmanager
    async def measured():
        if asyncio.current_task() is caller:
            scopes.append("write")
        async with transaction() as session:
            yield session

    monkeypatch.setattr(state.db, "transaction", measured)
    reply = await scoring.post(client, candidate, 150)
    assert scopes == ["write"]
    assert scoring.check(reply, "post", "/v1/scoring", 200)["decision"] == "REVIEW"
    retry = await scoring.post(client, candidate, 150)
    assert reply.content == retry.content
    for r in (reply, retry):
        assert all(field not in r.text and field not in str(r.headers) for field in PRIVATE)
    await state.shadow.queue.join()
    stats = await metrics(client)
    assert stats["fraud_exploration_eligible_total"] == stats["fraud_exploration_routed_total"] == 1
    assert stats["fraud_exploration_propensity_min"] == 0.03
    assert stats["fraud_shadow_disagreement_total"] == 1
    assert stats["fraud_shadow_decision_agreement_ratio"] == 0
    assert stats["fraud_shadow_score_abs_diff_sum"] == pytest.approx(0.989)
    assert (await scoring.post(client, retained, 150)).json()["decision"] == "BLOCK"
    await scoring.set_rule(client, "HARD_BLOCK", "BLOCK", 0)
    assert (await scoring.post(client, blocked, 150)).json()["decision"] == "BLOCK"
    await state.shadow.queue.join()
    async with state.db.session() as session:
        rows = (
            await session.execute(
                text("""
            SELECT t.external_tx_id,f.raw_decision,f.decision,f.is_explored,f.logged_propensity,c.case_source,
                f.exploration_policy_version,o.chronon_snapshot,f.feature_vector
            FROM transactions t JOIN fraud_predictions f ON f.transaction_id=t.id
            JOIN scoring_outbox o ON o.transaction_id=t.id LEFT JOIN review_cases c ON c.transaction_id=t.id
        """)
            )
        ).all()
    assert len(rows) == 3
    evidence = {r[0]: r[1:6] for r in rows}
    assert evidence[candidate] == ("BLOCK", "REVIEW", True, 0.03, "exploration")
    assert evidence[retained] == ("BLOCK", "BLOCK", False, 0.97, "policy")
    assert evidence[blocked] == ("BLOCK", "BLOCK", False, 1.0, "policy")
    for key, *_, version, snap, vector in rows:
        if key == candidate:
            assert version == "exp-v1-block-to-review"
        assert snap["schema_hash"] == SCHEMA_HASH and snap["features_16"] == vector
        assert len(vector) == 16 and len(json.dumps(snap).encode()) < 1024
    await state.projection_batcher.flush()
    producer = AsyncMock()
    assert await relay_batch(state.db, producer) == 3
    for call in producer.send_and_wait.await_args_list:
        assert not PRIVATE.intersection(json.loads(call.kwargs["value"]))
    assert (await metrics(client))["fraud_exploration_eligible_total"] == 2


@pytest.mark.asyncio
async def test_kafka_strips_private_keys(monkeypatch):
    from uuid import uuid4

    from backend.app.workers import outbox_relay as relay

    data = {
        "decision": "BLOCK",
        "_chronon_snapshot": {"features_16": [1] * 16},
        "_new_private": "secret",
        "extension": [{"_chronon_snapshot": "secret", "public": 1}],
        "_traceparent": "00-" + "1" * 32 + "-" + "2" * 16 + "-01",
        "_policy": {},
        "_shadow": {},
    }
    monkeypatch.setattr(
        relay, "claim", AsyncMock(return_value=("lease", [(uuid4(), "card", data, 0, 4, data["_traceparent"])]))
    )
    monkeypatch.setattr(relay, "finish", AsyncMock(return_value=1))
    producer = AsyncMock()
    assert await relay_batch(None, producer) == 1
    kw = producer.send_and_wait.await_args.kwargs
    event = json.loads(kw["value"])
    assert "_chronon_snapshot" not in event and not any(key.startswith("_") for key in event)
    assert event["extension"] == [{"public": 1}]
    assert kw["headers"] == [("traceparent", data["_traceparent"].encode("ascii"))]


@pytest.mark.asyncio
async def test_exploration_does_not_inflate_disagreement(live, monkeypatch):
    client, state = live
    monkeypatch.setattr(state.settings, "exploration_rate", 0.03)
    monkeypatch.setattr(state.settings, "exploration_salt", SecretStr(SALT))
    monkeypatch.setattr(state.registry, "predict", lambda role, row: 0.99)
    key = next(str(i) for i in range(1000) if bucket(str(i)) < 0.03)
    reply = await scoring.post(client, key, 150)
    assert reply.status_code == 200 and reply.json()["decision"] == "REVIEW"
    await state.shadow.queue.join()
    async with state.db.session() as s:
        assert (
            await s.execute(
                text("""SELECT f.is_explored,f.raw_decision,o.payload->'_shadow'->>'action'
        FROM fraud_predictions f JOIN scoring_outbox o USING(transaction_id)""")
            )
        ).one() == (True, "BLOCK", "BLOCK")
    values = await metrics(client)
    assert values["fraud_shadow_disagreement_total"] == 0
    assert values["fraud_shadow_decision_agreement_ratio"] == 1
    assert values["fraud_shadow_score_abs_diff_count"] == 1


def test_doubly_robust_and_cuped():
    import numpy as np

    from ml.src.counterfactual_ope import cuped_savings_estimate, doubly_robust_expected_loss

    # Exactly one reviewed child per four identical contexts. Balanced residuals.
    mu = np.repeat([8.0, 12.0, 8.0, 12.0], 4)
    reward = mu + np.repeat([-1.0, -1.0, 1.0, 1.0], 4)
    actions = np.tile(["REVIEW", "BLOCK", "BLOCK", "BLOCK"], 4)
    target = np.full(len(mu), "REVIEW")
    prop = np.where(actions == target, 0.25, 0.75)
    loss = np.where(actions == target, reward, 0.0)
    for p, model in ((prop, mu), (prop, np.zeros_like(mu)), (np.where(actions == target, 0.5, 0.5), mu)):
        result = doubly_robust_expected_loss(loss, actions, target, p, np.where(actions == target, model, 0), model)
        assert result["expected_loss"] == pytest.approx(mu.mean())
        if model is mu:
            assert result["dr_variance"] < result["ips_variance"]
    with pytest.raises(ValueError):
        doubly_robust_expected_loss(loss, actions, target, prop * 0, mu, mu)
    baseline = cuped_savings_estimate(reward, mu)
    assert baseline["theta"] == pytest.approx(1.0)
    assert baseline["variance_reduction_pct"] == pytest.approx(80)
    assert baseline["adjusted_variance"] == pytest.approx(
        np.var(reward, ddof=1) * (1 - np.corrcoef(reward, mu)[0, 1] ** 2)
    )
    for x in (np.ones_like(mu), reward - mu):
        null = cuped_savings_estimate(mu, x)
        assert null["adjusted_variance"] <= null["unadjusted_variance"]
        assert null["variance_reduction_pct"] == pytest.approx(0, abs=1e-9)


def test_group_sequential():
    from ml.src.counterfactual_ope import gst_obrien_fleming_boundary

    table = gst_obrien_fleming_boundary([25, 50, 75, 100], 100)
    assert sum(item["alpha_increment"] for item in table) == pytest.approx(0.05, abs=1e-10)
    assert all(item["alpha_increment"] > 0 for item in table)
    assert table[0]["z_boundary"] == pytest.approx(3.919928, abs=1e-5)
    assert 1.96 < table[-1]["z_boundary"] < 2.1
    assert table[-1]["alpha_spent"] == pytest.approx(0.05)
    assert gst_obrien_fleming_boundary([100], 100)[0]["z_boundary"] == pytest.approx(1.959964, abs=1e-5)
    for bad in ([0, 100], [50, 50], [101], [60, 40]):
        with pytest.raises(ValueError):
            gst_obrien_fleming_boundary(bad, 100)


def test_composite_conditional_drift_and_freshness():
    import numpy as np

    from ml.src.composite_drift import evaluate_composite_7proxy_drift as evaluate

    n = 400
    x = np.zeros((n, 16))
    x[:, 0] = np.repeat([25.0, 75.0, 125.0, 600.0], 100)
    reference = {
        "schema_hash": SCHEMA_HASH,
        "features": x,
        "scores": np.full(n, 0.1),
        "decisions": ["REVIEW"] * n,
        "raw_decisions": ["BLOCK"] * 200 + ["REVIEW"] * 200,
        "shadow_decisions": ["BLOCK"] * 200 + ["REVIEW"] * 200,
        "shadow_scores": np.full(n, 0.1),
        "p0": np.full(n, 0.05),
        "p1": np.full(n, 0.15),
        "labels": np.zeros(n),
        "case_source": ["exploration"] * 200 + ["policy"] * 200,
        "ot_age_days": np.full(n, 4.0),
        "label_age_days": np.full(n, 1.0),
    }
    same = evaluate(reference, reference)
    assert len(same) == 7 and not same["feature_drift"]["breached"]
    assert not same["operational_proxies"]["exploration_shift"]
    assert same["freshness_sufficiency"]["PSMT"]["status"] == "NO_EVIDENCE"
    delayed = evaluate(reference, {**reference, "ot_age_days": np.full(n, 13.0), "label_age_days": np.full(n, 12.0)})
    assert delayed["freshness_sufficiency"]["early_label"]["status"] == "FRESHNESS_BREACH"
    assert not delayed["upstream_contract_and_blindspot_audit"]["pure_concept_drift_blindspot_mitigated"]
    wider = evaluate(reference, {**reference, "scores": np.full(n, 0.6), "p1": np.full(n, 0.8)})
    assert wider["score_action_shift"]["breached"]
    assert wider["epistemic_uncertainty_and_coverage"]["width"]["breached"]
    concept = evaluate(reference, {**reference, "labels": np.repeat([1.0, 0.0], 200)})
    assert not concept["feature_drift"]["breached"]
    assert concept["operational_proxies"]["exploration_shift"]
    assert not concept["operational_proxies"]["policy_shift"]
    assert concept["upstream_contract_and_blindspot_audit"]["pure_concept_drift_blindspot_mitigated"]
    assert len(concept["epistemic_uncertainty_and_coverage"]["slices"]) == 4
    slices = concept["epistemic_uncertainty_and_coverage"]["slices"]
    assert {k: v["calibration_residual"] for k, v in slices.items()} == pytest.approx(
        {"<50": 0.9, "[50,100)": 0.9, "[100,500)": -0.1, ">=500": -0.1}
    )
    assert {k: v["coverage_residual"] for k, v in slices.items()} == pytest.approx(
        {"<50": 0.85, "[50,100)": 0.85, "[100,500)": -0.05, ">=500": -0.05}
    )
    change = x.copy()
    change[:, 5] = 20
    shifted = evaluate(
        reference,
        {
            **reference,
            "features": change,
            "shadow_scores": np.full(n, 0.7),
            "shadow_decisions": ["APPROVE"] * n,
            "ot_age_days": np.full(n, 60.0),
            "label_age_days": np.full(n, 30.0),
            "efw": [1] * n,
            "three_ds": [0] * n,
        },
    )
    assert shifted["feature_drift"]["breached"] and len(shifted["feature_drift"]["columns"]) == 16
    assert shifted["cross_model_disagreement"]["rate"] == 1
    assert shifted["cross_model_disagreement"]["mean_abs_diff"] == pytest.approx(0.6)
    assert shifted["cross_model_disagreement"]["breached"]
    assert shifted["freshness_sufficiency"]["PSMT"]["sufficiency"] == pytest.approx(np.exp(-0.6))
    assert shifted["freshness_sufficiency"]["PSMT"]["status"] == "FRESHNESS_BREACH"
    assert not shifted["upstream_contract_and_blindspot_audit"]["pure_concept_drift_blindspot_mitigated"]
    assert shifted["operational_proxies"]["efw_rate"] == 1
    assert shifted["operational_proxies"]["three_ds_rate"] == 0
    missing = evaluate(reference, {**reference, "labels": np.full(n, np.nan)})
    assert not missing["upstream_contract_and_blindspot_audit"]["pure_concept_drift_blindspot_mitigated"]
    assert missing["freshness_sufficiency"]["OT"]["status"] == "NO_EVIDENCE"
    with pytest.raises(ValueError):
        evaluate(reference, {**reference, "schema_hash": "bad"})


@pytest.mark.asyncio
async def test_chronon_point_in_time(live):
    from ml.src.chronon_consistency import SNAPSHOT_QUERY, compare_snapshots

    client, state = live
    for i, stamp in enumerate(["10:00:00", "10:00:01", "11:00:00", "11:00:00"]):
        key = f"chronon-{i}"
        payload = scoring.body(key, 120.56)
        payload.update(card_uid="card_2001_addr_110", device_id="shared", tx_timestamp=f"2026-12-01T{stamp}Z")
        assert (await client.post("/v1/scoring", json=payload, headers={"Idempotency-Key": key})).status_code == 200
    async with state.db.session() as session:
        rows = list((await session.scalars(text(SNAPSHOT_QUERY))).all())
    report = compare_snapshots(rows, state.registry.meta)
    assert report["status"] == "CHRONON_PARITY_PASS" and report["max_abs_diff"] < 1e-6
    assert len(report["columns"]) == 16 and report["rows"] == 4
    assert rows[-1]["_chronon_snapshot"]["features_16"][5] == 2
    rows[-1]["_chronon_snapshot"]["features_16"][5] += 1e-3
    skew = compare_snapshots(rows, state.registry.meta)
    assert skew["status"] == "CHRONON_SKEW_DETECTED"
    assert skew["columns"]["card_tx_count_1h"]["skew_breached"]
    assert skew["max_abs_diff"] == pytest.approx(0.001)
    rows[0]["_chronon_snapshot"]["schema_hash"] = "invalid"
    with pytest.raises(ValueError):
        compare_snapshots(rows, state.registry.meta)


def test_audit_evidence_and_floor():
    from scripts.ml_test_score_audit import audit, render

    report = audit()
    baseline = audit("v2.2.1")
    for result in (baseline, report):
        assert len(result["tests"]) == 28 and len({v["id"] for v in result["tests"]}) == 28
        assert result["overall_score"] == min(result["section_score"].values())
        assert set(result["section_score"]) == {"Data", "Model", "Infrastructure", "Monitoring"}
        for section, score in result["section_score"].items():
            rows = [v for v in result["tests"] if v["section"] == section]
            assert len(rows) == 7 and score == sum(row["score"] for row in rows)
            assert all(row["score"] in (0.0, 0.5, 1.0) and (row["verified"] or row["score"] == 0) for row in rows)
        assert all(v == "NOT_VERIFIED" for v in result["production_observation_gap"].values())
        assert "NOT_VERIFIED" in render(result)
        json.dumps(result, allow_nan=False)
    assert report["section_score"]["Monitoring"] > baseline["section_score"]["Monitoring"]
    stripped = audit(exclude={"ml/src/chronon_consistency.py"})
    assert stripped["section_score"]["Monitoring"] < report["section_score"]["Monitoring"]
    assert any(row["score"] == 0 for row in report["tests"] if row["id"] == "Model 2")


def test_unsupported_target():
    from ml.src.counterfactual_ope import doubly_robust_expected_loss as estimate

    with pytest.raises(ValueError, match="^Target action lacks overlap support$"):
        estimate([4, 0], ["REVIEW", "BLOCK"], ["APPROVE", "BLOCK"], [0.03, 0.97], [4, 0], [2, 0])
    with pytest.raises(ValueError, match="^Target action lacks overlap support$"):
        estimate([4, 0], ["REVIEW", "BLOCK"], ["BLOCK", "REVIEW"], [0.03, 1], [4, 0], [2, 0])


def test_rate_kill_switch(monkeypatch):
    from backend.app.services.exploration import evaluate_exploration
    from scripts.verify_compose import RELEASE, compose

    monkeypatch.setenv("FRAUD_EXPLORATION_RATE", "0.0")
    env = json.loads(compose(RELEASE, ["--format", "json"]))["services"]["backend"]["environment"]
    cfg = Settings(exploration_rate=float(env["FRAUD_EXPLORATION_RATE"]), exploration_salt=SALT)
    assert cfg.exploration_rate == 0.0
    assert all(
        evaluate_exploration(f"bounded-{i}", 150, "BLOCK", "model", cfg) == ("BLOCK", False, 1.0) for i in range(5000)
    )


@pytest.mark.asyncio
async def test_legacy_outbox_filters(live):
    client, state = live
    first = await scoring.post(client, "legacy")
    assert first.status_code == 200
    await state.shadow.queue.join()
    async with state.db.session() as s:
        payload, trace, snapshot = (
            await s.execute(text("SELECT payload,traceparent,chronon_snapshot FROM scoring_outbox"))
        ).one()
    assert trace == first.headers["traceparent"] and len(snapshot["features_16"]) == 16
    assert set(payload) == set(first.json()) | {"_policy", "_shadow"}
    # Both filters as shipped in v2.2.1, before the relay adds metadata.
    replay = {k: v for k, v in payload.items() if k not in ("_policy", "_shadow")}
    published = {k: v for k, v in payload.items() if k not in ("_policy", "_shadow")}
    assert replay == published == first.json()
    # A single SKIP LOCKED claim must start after both writers have committed.
    await state.projection_batcher.flush()
    producer = AsyncMock()
    assert await relay_batch(state.db, producer) == 1
    wire = json.loads(producer.send_and_wait.await_args.kwargs["value"])
    assert wire.pop("event_id") == first.json()["transaction_id"]
    assert wire.pop("metadata")["queue_lambda"] >= 0
    assert wire == published
    assert (await scoring.post(client, "legacy")).json() == replay


def test_auditor_inspects_slice_assertions(monkeypatch):
    from pathlib import Path

    from scripts.ml_test_score_audit import audit

    raw = Path.read_text

    def mutated(path, *args, **kwargs):
        source = raw(path, *args, **kwargs)
        if path.name == "test_policy_evaluation.py":
            return source.replace('s["loss"] for s in report["slices"]', 's["n"] for s in report["slices"]')
        if path.name == "test_v3_exploration_and_monitoring.py":
            return source.replace(
                'v["calibration_residual"] for k, v in slices.items()', 'v["n"] for k, v in slices.items()'
            )
        return source

    monkeypatch.setattr(Path, "read_text", mutated)
    scores = {row["id"]: row["score"] for row in audit()["tests"]}
    assert scores["Model 6"] == scores["Monitoring 7"] == 0.5


@pytest.mark.asyncio
async def test_msprt_identical_raw_blocks(live):
    from datetime import UTC, datetime, timedelta

    from ml.src.shadow_msprt import evaluate_shadow

    client, state = live
    models = (await client.get("/v1/models")).json()
    versions = {obj["state"]: obj["model_version"] for obj in models}
    params = {"active": versions["CHAMPION"], "shadow": versions["CHALLENGER"], "schema": SCHEMA_HASH}
    async with state.db.transaction() as session:
        await session.execute(
            text("""
        WITH input AS (
          INSERT INTO transactions(id,external_tx_id,idempotency_key,card_uid,amount,tx_timestamp)
          SELECT gen_random_uuid(),'raw-'||i,'raw-'||i,'msprt',150,now()-interval '60 days'
          FROM generate_series(1,2000) AS g(i) RETURNING id,tx_timestamp,external_tx_id
        ), sample AS MATERIALIZED (
          SELECT *,split_part(external_tx_id,'-',2)::integer <= 60 AS explored FROM input
        ), active AS (
          INSERT INTO fraud_predictions(transaction_id,model_version,calibrated_prob,decision,raw_decision,
                is_explored,logged_propensity,exploration_policy_version,latency_ms)
          SELECT id,:active,0.99,CASE WHEN explored THEN 'REVIEW' ELSE 'BLOCK' END,'BLOCK',explored,
                 CASE WHEN explored THEN 0.03 ELSE 0.97 END,'exp-v1-block-to-review',1 FROM sample
        ), shadow AS (
          INSERT INTO shadow_predictions(transaction_id,model_version,calibrated_prob) SELECT id,:shadow,0.99 FROM sample
        ), outbox AS (
          INSERT INTO scoring_outbox(transaction_id,request_hash,payload,projected)
          SELECT id,repeat('0',64),'{"_policy":{"policy_version":"1.1"}}'::jsonb,true FROM sample
        )
        INSERT INTO consumed_scoring_events(event_id,transaction_id,payload,observed_label,label_observed_at)
        SELECT id,id,jsonb_build_object('schema_hash',CAST(:schema AS text)),true,tx_timestamp+interval '1 day' FROM sample
        """),
            params,
        )
        assert (
            await session.scalar(text("SELECT count(*) FROM fraud_predictions WHERE is_explored AND decision='REVIEW'"))
            == 60
        )
    result = await evaluate_shadow(state.db, params["active"], params["shadow"], datetime.now(UTC) + timedelta(days=1))
    assert result.n == 2000
    assert result.mean_savings == 0.0 and result.verdict == "KEEP_CHAMPION"
