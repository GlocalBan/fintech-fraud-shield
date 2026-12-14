import asyncio
import math
from time import perf_counter_ns

import pandas as pd
import pytest
from redis.asyncio import Redis
from redis.exceptions import ResponseError

from backend.app.feature_store.redis_online_store import RedisOnlineStore
from ml.src.offline_feature_store import compute_features
from shared.feature_spec import load_feature_spec

T = 1_800_000_000
REQUESTED = (
    "card_tx_count_1h",
    "card_tx_count_24h",
    "card_amt_sum_24h",
    "card_amt_mean_7d",
    "card_amt_zscore_7d",
    "time_since_last_tx_sec",
    "device_unique_cards_24h",
)


def event(number, offset, amount, card=1, device="phone"):
    return {
        "external_tx_id": f"ext-{number:04d}",
        "tx_ts": T + offset,
        "amount": amount,
        "card_uid": f"card_{card}_addr_110",
        "device_id": device,
    }


def sequence():
    events = [
        event(1, -604801, 900.99),
        event(2, -604800, 10.50),
        event(3, -86401, 18.25),
        event(4, -86400, 20.50),
        event(5, -3601, 30),
        event(6, -3600, 30),
        event(7, -3599, 30),
        event(8, -3599, 30),
        event(9, -2, 40, 2),
        event(10, -1, 20, 3, None),
        event(11, 0, 80),
        event(12, 0, 90, 1, ""),
        event(13, 0.000001, 1.50),
        event(14, 1, 25.01, 3, None),
    ]
    # High amounts one cent apart exercise cancellation in the population variance.
    events.extend([event(15, 2, 999999.98, 5), event(16, 3, 999999.99, 5), event(17, 4, 0, 5)])
    for i in range(72):
        device = ("shared", "phone", "shared", None, "", "tablet")[i % 6]
        events.append(event(100 + i, 5 + i // 3, (10 + (i * 37) % 18000) / 100, 1 + i % 7, device))
    events.insert(34, events[30].copy())
    events.append(event(200, 604830, 101))
    return events


async def state(client):
    return {key: (await client.dump(key), await client.pexpiretime(key)) async for key in client.scan_iter()}


@pytest.mark.asyncio
async def test_live_redis_parity(compose_service):
    events = sequence()
    assert len(events) >= 60
    offline = compute_features(pd.DataFrame(events)).set_index("external_tx_id")
    model = load_feature_spec().model_columns
    assert offline.index.is_unique and len(offline) == len(events) - 1
    target = offline.loc["ext-0011"]
    assert (target.card_tx_count_1h, target.card_tx_count_24h, target.device_unique_cards_24h) == (3, 5, 2)
    assert target.card_amt_mean_7d == pytest.approx((10.50 + 18.25 + 20.50 + 4 * 30) / 7)
    service = {
        "image": "redis:7-alpine",
        "mem_limit": "512m",
        "command": [
            "redis-server",
            "--save",
            "",
            "--appendonly",
            "no",
            "--latency-tracking-info-percentiles",
            "50",
            "95",
            "99",
        ],
        "healthcheck": {"test": ["CMD", "redis-cli", "ping"], "interval": "1s", "timeout": "3s", "retries": 30},
    }
    with compose_service("redis", 6379, service) as port:
        async with (
            asyncio.timeout(180),
            Redis(host="127.0.0.1", port=port, socket_timeout=5, socket_connect_timeout=5) as client,
        ):
            assert await client.ping()
            store = RedisOnlineStore(client)
            with pytest.raises(ValueError, match="schema_hash"):
                RedisOnlineStore(client, schema_hash="0" * 64)
            with pytest.raises(ValueError):
                await store.lookup(**dict(events[0], amount=1.005))
            await client.script_flush()
            delay_ms = []
            maximum = 0.0
            for i, row in enumerate(events):
                if i == 23:
                    await client.script_flush()
                if i in (0, 10, 34, len(events) - 1):
                    before = await state(client)
                    probe = await store.lookup(**row, read_only=True)
                    assert before == await state(client)
                started = perf_counter_ns()
                actual = await store.lookup(**row)
                delay_ms.append((perf_counter_ns() - started) / 1e6)
                if i in (0, 10, 34, len(events) - 1):
                    assert probe == actual
                if i == 12:
                    assert await store.lookup(**events[10], read_only=True) == pytest.approx(
                        offline.loc["ext-0011"].to_dict(), abs=1e-8, rel=0
                    )
                if i == 34:
                    assert before == await state(client)
                assert set(actual) == set(model) | set(REQUESTED)
                for field in actual:
                    diff = abs(offline.at[row["external_tx_id"], field] - actual[field])
                    assert diff < 1e-6, (row["external_tx_id"], field, actual[field], diff)
                    maximum = max(maximum, diff)

            metrics = await client.info("latencystats")
            lua = metrics["latency_percentiles_usec_evalsha"]
            p95 = sorted(delay_ms)[math.ceil(len(delay_ms) * 0.95) - 1]
            print(f"Redis rows={len(events)} max_abs_diff={maximum:.12g} p95_round_trip_ms={p95:.6f} EVALSHA_us={lua}")
            assert lua["p95"] < 3000, "Redis EVALSHA p95 must stay below 3 ms"
            # A far-future write must actually evict history, even when the lookup would filter it anyway.
            snapshot = await state(client)
            assert all(expiry > 0 for _, expiry in snapshot.values())
            card_key = next(k for k in snapshot if k.endswith(b":card:card_1_addr_110"))
            assert await client.zcard(card_key) == 1
            replay = events[-1]
            with pytest.raises(ResponseError, match="conflicting"):
                await store.lookup(**dict(replay, card_uid="other"))
            assert snapshot == await state(client)

            race = event(201, 604831, 20)
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(store.lookup(**race)) for _ in range(20)]
            assert all(task.result()["card_tx_count_1h"] == 1 for task in tasks)
            following = await store.lookup(**event(202, 604832, 30), read_only=True)
            assert following["card_tx_count_1h"] == 2
            assert following["card_amount_sum_1h"] == 121
            assert following["device_tx_count_1h"] == 2
