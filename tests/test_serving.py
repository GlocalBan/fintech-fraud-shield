import json
import secrets
from unittest.mock import AsyncMock, MagicMock, Mock

import joblib
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.ml.serving import Registry
from backend.app.services import model_service
from backend.app.services.model_service import transition
from backend.app.services.rule_engine import match_rule
from shared.feature_spec import ROOT

BUNDLE = ROOT / "ml/artifacts/v20"
FEATURES = {"TransactionAmt": 120, "ProductCD": "W", "card1": 2001, "addr1": 110, "P_emaildomain": "gmail.com"}
BODY = {
    "external_tx_id": "demo",
    "tx_timestamp": "2026-12-01T11:00:00Z",
    "card_uid": "card_2001_addr_110",
    "amount": 120,
    "features": FEATURES,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [None, " " * 24, "short", "changeme", "changemechangeme"])
async def test_strict_startup(monkeypatch, token):
    monkeypatch.setenv("FRAUD_REQUIRE_ADMIN_TOKEN", "true")
    if token is None:
        monkeypatch.delenv("FRAUD_ADMIN_TOKEN", raising=False)
    else:
        monkeypatch.setenv("FRAUD_ADMIN_TOKEN", token)
    app = create_app()
    with pytest.raises(RuntimeError, match="FRAUD_ADMIN_TOKEN"):
        async with app.router.lifespan_context(app):
            pytest.fail("accepted invalid release token")


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["promote", "rollback"])
async def test_admin_token(monkeypatch, event):
    token = secrets.token_hex(24)
    monkeypatch.setenv("FRAUD_ADMIN_TOKEN", token)
    monkeypatch.setenv("FRAUD_REQUIRE_ADMIN_TOKEN", "true")
    app = create_app()
    app.state.error = None
    app.state.db = MagicMock()
    app.state.registry = Mock()
    swap = AsyncMock(return_value={})
    monkeypatch.setattr(model_service, "swap", swap)
    url = f"/v1/models/candidate/{event}"
    header = ("X-Admin-Token", token)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        assert (await client.post(url)).status_code == 401
        assert (await client.post(url, headers={"X-Admin-Token": "wrong"})).status_code == 403
        assert (await client.post(url, headers=[header, header])).status_code == 403
        app.state.db.transaction.assert_not_called()
        assert (await client.post(url, headers=[header])).status_code == 200
        swap.assert_awaited_once()
        assert swap.await_args.kwargs["rollback"] == (event == "rollback")
        monkeypatch.delenv("FRAUD_ADMIN_TOKEN")
        monkeypatch.delenv("FRAUD_REQUIRE_ADMIN_TOKEN")
        app.state.settings = Settings()
        assert (await client.post(url)).status_code == 401
        monkeypatch.setenv("FRAUD_REQUIRE_ADMIN_TOKEN", "false")
        app.state.settings = Settings()
        assert (await client.post(url)).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "PUT"])
async def test_rules_admin_token(monkeypatch, method):
    token = secrets.token_hex(24)
    monkeypatch.setenv("FRAUD_ADMIN_TOKEN", token)
    app = create_app()
    app.state.error = None
    db = app.state.db = MagicMock()
    db.session.return_value.__aenter__.return_value.scalars = AsyncMock(return_value=[])
    app.state.config = Mock(changed=AsyncMock())
    rule = {
        "rule_id": "FORCE_REVIEW",
        "priority": 1,
        "enabled": True,
        "all": [{"field": "amount", "op": "gte", "value": 200}],
        "action": "REVIEW",
    }
    url = "/v1/rules" if method == "GET" else "/v1/rules/" + rule["rule_id"]
    body = None if method == "GET" else rule
    header = ("X-Admin-Token", token)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as client:
        for headers, expected in [
            ([], 401),
            ([("X-Admin-Token", "")], 403),
            ([("X-Admin-Token", "wrong")], 403),
            ([header, header], 403),
        ]:
            response = await client.request(method, url, json=body, headers=headers)
            assert response.status_code == expected
        db.session.assert_not_called()
        db.transaction.assert_not_called()
        app.state.config.changed.assert_not_awaited()

        response = await client.request(method, url, json=body, headers=[header])
        assert response.status_code == 200
        assert response.json() == ([] if method == "GET" else rule)
        if method == "PUT":
            app.state.config.changed.assert_awaited_once()

        app.state.settings = Settings(admin_token=None, require_admin_token=False)
        assert (await client.request(method, url, json=body)).status_code == 200


@pytest.mark.asyncio
async def test_seed_role_thresholds():
    session = MagicMock(execute=AsyncMock(), scalar=AsyncMock(return_value=None))
    registry = Mock(
        uris={"champion": "champion.onnx#a", "challenger": "challenger.onnx#b"},
        meta={
            "champion_family": "lightgbm",
            "challenger_family": "xgboost",
            "threshold_review": 0.1,
            "threshold_block": 0.8,
            "thresholds": {
                "champion": {"threshold_review": 0.1, "threshold_block": 0.8},
                "challenger": {"threshold_review": 0.2, "threshold_block": 0.9},
            },
        },
    )
    await model_service.seed(session, registry)
    rows = [call.args[0] for call in session.add.call_args_list]
    assert {m.state: (m.threshold_review, m.threshold_block) for m in rows} == {
        "CHAMPION": (0.1, 0.8),
        "CHALLENGER": (0.2, 0.9),
    }


def test_registry_and_selective_explanations():
    registry = Registry(BUNDLE)
    row = registry.vector(FEATURES, dict.fromkeys(registry.order[5:], 0))
    assert row.dtype == np.float32 and row.tolist() == [[120, 4, 2001, 110, 16] + [0] * 11]
    assert registry.single("champion", row) == pytest.approx(0.016520844882797335, abs=1e-7)
    assert registry.ensemble["weights"] == [1.0, 0.0, 0.0]
    assert registry.predict("champion", row) == pytest.approx(registry.blend(row, 1.0, registry.maps)[0], abs=1e-12)
    assert registry.predict("challenger", row) == pytest.approx(0.01088451429076442, abs=1e-7)
    shap = registry.explainers["champion"]
    registry.explainers["champion"] = Mock(wraps=shap)
    assert registry.reasons("champion", row, "APPROVE") == []
    registry.explainers["champion"].shap_values.assert_not_called()
    baseline = np.ravel(joblib.load(BUNDLE / "shap_explainer.joblib").shap_values(row))
    xgb = joblib.load(BUNDLE / "runtime/shap_explainer.joblib")["challenger"]
    np.testing.assert_allclose(registry.contributions("champion", row), baseline, atol=1e-8, rtol=0)
    registry.ensemble = {**registry.ensemble, "weights": [0.6, 0.4, 0.0]}
    expected = 0.6 * baseline + 0.4 * np.ravel(xgb.shap_values(row))
    assert np.max(abs(expected - baseline)) > 1e-5
    np.testing.assert_allclose(registry.contributions("baseline", row), baseline, atol=1e-8, rtol=0)
    for action in ["BLOCK", "REVIEW"]:
        top = registry.reasons("champion", row, action)
        assert [e["feature"] for e in top] == [registry.order[i] for i in np.argsort(-abs(expected))[:3]]
        for e in top:
            assert e["direction"] == ("UP" if e["contribution"] > 0 else "DOWN")
            assert e["contribution"] == pytest.approx(expected[registry.order.index(e["feature"])], abs=1e-8)
    assert registry.vector(
        {**FEATURES, "addr1": None, "P_emaildomain": "unknown.xyz"}, dict.fromkeys(registry.order[5:], 0)
    )[0, 3:5].tolist() == [-1, -1]


def test_first_match_and_missing_fields():
    rule = {
        "priority": 2,
        "rule_id": "HARD_BLOCK",
        "enabled": True,
        "action": "BLOCK",
        "all": [{"field": "amount", "op": "gte", "value": 10}],
    }
    force = {**rule, "rule_id": "FORCE_REVIEW", "action": "REVIEW"}
    assert match_rule({"amount": 10}, [rule, force])["action"] == "REVIEW"
    assert match_rule({"amount": 10}, [force, {**rule, "priority": 1}])["action"] == "BLOCK"
    assert match_rule({}, [rule]) is None
    assert match_rule({"amount": "10"}, [rule]) is None
    assert match_rule({"amount": 10}, [{**rule, "enabled": False}]) is None
    assert match_rule({}, []) is None


@pytest.mark.parametrize(
    "machine,state,event,target",
    [
        ("review-case-state", "OPEN", "claim", "IN_REVIEW"),
        ("review-case-state", "OPEN", "resolve", None),
        ("review-case-state", "RESOLVED", "claim", None),
        ("model-lifecycle", "CHALLENGER", "promote", "CHAMPION"),
        ("model-lifecycle", "RETIRED", "promote", None),
    ],
)
def test_transition(machine, state, event, target):
    if target:
        assert transition(machine, state, event) == target
    else:
        with pytest.raises(HTTPException) as error:
            transition(machine, state, event)
        assert error.value.status_code == 409


@pytest.mark.parametrize("defect", ["missing", "hash", "corrupt"])
def test_invalid_artifact_fail_closed(tmp_path, monkeypatch, defect, admin_token):
    meta = json.loads((BUNDLE / "metadata.json").read_text(encoding="utf-8"))
    if defect == "hash":
        meta["schema_hash"] = "0" * 64
    if defect == "corrupt":
        for name in ("champion.onnx", "challenger.onnx", "calibrator.joblib", "shap_explainer.joblib"):
            (tmp_path / name).write_bytes((BUNDLE / name).read_bytes())
        (tmp_path / "champion.onnx").write_bytes(b"broken")
    (tmp_path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setenv("MODEL_ARTIFACTS_DIR", str(tmp_path))
    with TestClient(create_app(Settings())) as client:
        assert client.get("/healthz").status_code == 503
        assert client.get("/readyz").status_code == 503
        response = client.post("/v1/scoring", json=BODY, headers={"Idempotency-Key": "sample"})
        assert response.status_code == 503
        assert response.json()["code"] == ("SCHEMA_HASH_MISMATCH" if defect == "hash" else "DEPENDENCY_UNAVAILABLE")
