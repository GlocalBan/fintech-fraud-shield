"""Contract v2 graph windows and the two-command hot path on live Redis."""

import hashlib
import json

import pandas as pd
import pytest
from redis.asyncio import Redis

from backend.app.feature_store.redis_online_store import RedisOnlineStore
from backend.app.ml.serving import Registry, SchemaMismatch
from ml.src.offline_feature_store import compute_features
from shared.feature_spec import ROOT, SCHEMA_HASH, load_feature_spec

OLD = "fdfdcf2da1e46c3a32ef5762c24fd35a9447d74ea89a1a6c7ca845f91d522f07"
GRAPH = (
    "distinct_devices_per_card_7d",
    "distinct_cards_per_email_24h",
    "distinct_cards_per_device_1h",
    "distinct_email_keys_per_card_7d",
)
T = 1800000000


def test_schema_v2():
    spec = load_feature_spec().contract
    assert spec["version"] == "2.0"
    assert len(set(spec["required"])) == len(spec["required"]) == 16
    assert tuple(spec["x-model-feature-order"][-4:]) == GRAPH
    assert spec["x-aliases"]["distinct_cards_per_device_24h"] == "device_distinct_cards_24h"
    assert (
        hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        == SCHEMA_HASH
    )
    for key in GRAPH:
        assert spec["properties"][key] == {"type": "integer", "minimum": 0, "default": 0}


def test_stale_artifact(tmp_path):
    meta = json.loads((ROOT / "contracts/feature-contract.json").read_text(encoding="utf-8"))
    stale = {"schema_hash": OLD, "feature_order": meta["required"][:12]}
    (tmp_path / "metadata.json").write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(SchemaMismatch):
        Registry(tmp_path)


def event(i, dt, card="one", device="phone", domain="Gmail.COM ", address=110):
    return {
        "external_tx_id": str(i),
        "tx_ts": T + dt,
        "amount": 10,
        "card_uid": card,
        "device_id": device,
        "P_emaildomain": domain,
        "addr1": address,
    }


def sample():
    return [
        event(1, -604801, device="expired", domain="old.com"),
        event(2, -604800, device="tablet", domain="x.com"),
        event(3, -86401, card="gone"),
        event(4, -86400, card="two"),
        event(5, -3601, card="three", address=12),
        event(6, -3600, domain="gmail.com"),
        event(7, -3599, card="two"),
        event(8, -4, device=None, domain=None),
        event(9, -1, device="", domain=" "),
        event(10, 0, card="sibling"),
        event(11, 0),
        event(12, 0.000001),
    ]


def test_graph_as_of():
    rows = sample()

    def target(events):
        return compute_features(pd.DataFrame(events)).set_index("external_tx_id").loc["11", list(GRAPH)].tolist()

    assert target(rows) == [2, 2, 2, 2]
    assert target(rows[:-1] + [event(13, 1, "future"), event(14, 0, "peer")]) == [2, 2, 2, 2]
    assert target(rows[:-1] + [event(13, 1, device="mutated", domain="z.com")]) == [2, 2, 2, 2]


@pytest.mark.asyncio
async def test_graph_live(compose_service, monkeypatch):
    service = {"image": "redis:7-alpine", "healthcheck": {"test": ["CMD", "redis-cli", "ping"], "interval": "1s"}}
    with compose_service("redis", 6379, service) as port:
        async with Redis(host="127.0.0.1", port=port) as client:
            store = RedisOnlineStore(client)
            await store.preload()
            commands = []
            original = client.execute_command

            async def count(command, *args, **kwargs):
                commands.append(command)
                return await original(command, *args, **kwargs)

            monkeypatch.setattr(client, "execute_command", count)
            rows = sample() + [event(13, 1, "empty", None, None), event(14, 2, "blank", "", address=None)]
            expected = compute_features(pd.DataFrame(rows)).set_index("external_tx_id")
            error = 0.0
            for row in rows:
                commands.clear()
                actual = await store.lookup(**row, read_only=True)
                assert actual == await store.lookup(**row)
                assert commands == ["EVALSHA", "EVALSHA"]
                for k in (*GRAPH, "device_tx_count_1h", "device_distinct_cards_24h"):
                    error = max(error, abs(expected.at[row["external_tx_id"], k] - actual[k]))
            assert error < 1e-6
            assert all(actual[k] == 0 for k in GRAPH)
            for i in range(520):
                await store.lookup(**event(1000 + i, i + 10, str(i)))
                await store.lookup(**event(2000 + i, i + 10, "hot", str(i), str(i)))
            counts = [
                await client.zcard(k)
                async for k in client.scan_iter(match="{fraud:config:token}:*")
                if await client.type(k) == b"zset"
            ]
            assert max(counts) == 500 and counts.count(500) >= 3
            print("graph max_abs_diff", error, "EVALSHA=2 cap", max(counts))
