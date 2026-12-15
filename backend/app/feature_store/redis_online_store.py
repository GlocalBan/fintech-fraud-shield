"""Atomic history lookup for accepted transactions and read-only scoring probes."""

import asyncio
from decimal import Decimal
from pathlib import Path
from time import monotonic

from redis.asyncio import Redis
from redis.exceptions import RedisError

from backend.app.core.idempotency import KEY
from shared.feature_spec import MICROS, SCHEMA_HASH, load_feature_spec


def _units(value: Decimal | float, scale: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (Decimal, float, int)):
        raise TypeError("Expected a numeric amount or timestamp")
    number = Decimal(str(value))
    if not number.is_finite() or not 0 <= number <= maximum:
        raise ValueError("Invalid amount or timestamp")
    units = int(number * scale)
    if Decimal(units) / scale != number:
        raise ValueError("Amount requires cents and timestamp requires microseconds")
    return units


class CircuitBreaker:
    """One event loop owns the state. Ignore late completions from a previous generation."""

    def __init__(self, timeout_ms=15, failure_threshold=3, recovery_timeout_sec=10.0):
        self.timeout = timeout_ms / 1000
        self.threshold = failure_threshold
        self.recovery = recovery_timeout_sec
        self.state = "CLOSED"
        self.failures = 0
        self.retry_at = 0.0
        self.generation = 0

    def _open(self):
        self.generation += 1
        self.retry_at = monotonic() + self.recovery
        self.state = "OPEN"

    async def call(self, operation, **kwargs):
        if self.state == "HALF_OPEN":
            return None
        if self.state == "OPEN":
            if monotonic() < self.retry_at:
                return None
            self.state = "HALF_OPEN"
        generation = self.generation
        try:
            async with asyncio.timeout(self.timeout):
                result = await operation(**kwargs)
        except (RedisError, OSError, TimeoutError):
            if self.generation == generation:
                self.failures += 1
                if self.state == "HALF_OPEN" or self.failures >= self.threshold:
                    self._open()
            return None
        except BaseException:
            if self.generation == generation and self.state == "HALF_OPEN":
                self._open()
            raise
        if generation == self.generation:
            self.failures = 0
            self.state = "CLOSED"
        return result


class RedisOnlineStore:
    """Share the Redis pool across tasks. Ingest committed history in event-time order.

    Both histories and the replay receipt share one Redis Cluster hash slot. A receipt
    expires after the retention horizon. The database owns durable transaction identity.
    """

    def __init__(self, client: Redis, *, schema_hash: str = SCHEMA_HASH, timeout_ms: int = 15) -> None:
        self.breaker = CircuitBreaker(timeout_ms)
        spec = load_feature_spec(schema_hash)
        self._columns = spec.model_columns
        self._windows = (spec.hour * MICROS, spec.day * MICROS, spec.week * MICROS, spec.std_floor)
        source = Path(__file__).with_name("sliding_window.lua").read_text(encoding="utf-8")
        # redis-py retries EVALSHA after SCRIPT LOAD on NOSCRIPT.
        self._client = client
        self._script = client.register_script(source)

    def neutral(self):
        return dict.fromkeys(self._columns, 0.0)

    async def velocity(self, **kwargs):
        return await self.breaker.call(self.lookup, **kwargs)

    async def preload(self) -> None:
        await self._client.script_load(self._script.script)

    async def lookup(
        self,
        *,
        external_tx_id: str,
        tx_ts: Decimal | float,
        amount: Decimal | float,
        card_uid: str,
        device_id: str | None = None,
        read_only: bool = False,
    ) -> dict[str, float]:
        device = "" if device_id is None else device_id
        if not all(isinstance(key, str) and KEY.fullmatch(key) for key in (external_tx_id, card_uid)):
            raise ValueError("Invalid external_tx_id or card_uid")
        if not isinstance(device, str) or (device and not KEY.fullmatch(device)):
            raise ValueError("Invalid device_id")
        if not isinstance(read_only, bool):
            raise TypeError("read_only must be a boolean")
        timestamp = _units(tx_ts, MICROS, 9_007_199_254)
        cents = _units(amount, 100, 1_000_000)
        keys = [f"{{velocity}}:card:{card_uid}", f"{{velocity}}:device:{device}", f"{{velocity}}:seen:{external_tx_id}"]
        result = await self._script(
            keys=keys, args=[external_tx_id, card_uid, device, timestamp, cents, *self._windows, int(read_only)]
        )
        result[2] /= 100
        result[3] /= 100
        fields = dict(zip(self._columns, result[:7], strict=True))
        return {
            **fields,
            "card_amt_sum_24h": fields["card_amount_sum_24h"],
            "card_amt_mean_7d": float(result[7]),
            "card_amt_zscore_7d": float(result[8]),
            "time_since_last_tx_sec": float(result[9]),
            "device_unique_cards_24h": fields["device_distinct_cards_24h"],
        }
