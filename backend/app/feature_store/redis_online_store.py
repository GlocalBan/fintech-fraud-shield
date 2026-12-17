"""Atomic history lookup for accepted transactions and read-only scoring probes."""

import asyncio
import logging
from concurrent.futures import Future
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from threading import Thread
from time import monotonic

from redis.asyncio import Redis
from redis.exceptions import RedisError

from backend.app.core.idempotency import KEY
from shared.feature_spec import EDGE_CAP, MICROS, SCHEMA_HASH, email_key, load_feature_spec

logger = logging.getLogger("fraud.http.velocity")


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


class VelocityIO:
    """One private event loop owns Redis sockets and their deadlines, independent of SQL/HTTP callbacks."""

    def __init__(self):
        self.ready: Future[asyncio.AbstractEventLoop] = Future()
        self.thread = Thread(target=self._run, name="velocity-io")
        self.thread.start()
        self.loop = self.ready.result()

    def _run(self):
        async def serve():
            self.stop = asyncio.Event()
            self.ready.set_result(asyncio.get_running_loop())
            await self.stop.wait()

        try:
            asyncio.run(serve())
        except BaseException as exc:
            if not self.ready.done():
                self.ready.set_exception(exc)
            raise

    async def run(self, operation):
        if asyncio.get_running_loop() is self.loop:
            return await operation
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(operation, self.loop))

    async def close(self):
        self.loop.call_soon_threadsafe(self.stop.set)
        await asyncio.to_thread(self.thread.join)


class CircuitBreaker:
    """One event loop owns the state. Ignore late completions from a previous generation."""

    def __init__(self, timeout_ms=50, failure_threshold=5, recovery_timeout_sec=5.0):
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
        logger.warning("velocity_open")

    async def call(self, operation, **kwargs):
        if self.state == "HALF_OPEN":
            return None
        if self.state == "OPEN":
            if monotonic() < self.retry_at:
                return None
            self.state = "HALF_OPEN"
            logger.info("velocity_half_open")
        generation = self.generation
        try:
            async with asyncio.timeout(self.timeout):
                result = await operation(**kwargs)
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("velocity_unavailable %s", type(exc).__name__)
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
            if self.state == "HALF_OPEN":
                logger.info("velocity_recovered")
            self.state = "CLOSED"
        return result


CAS = """
local previous = redis.call('GET',KEYS[1]) or ''
local epoch = string.match(previous,'^(%d+):')
local incoming = ARGV[1]
-- Compare canonical nonnegative decimal strings without Lua's 53-bit limit.
if epoch and (#epoch > #incoming or (#epoch == #incoming and epoch >= incoming)) then return 0 end
redis.call('SET',KEYS[1],incoming .. ':' .. ARGV[2],'EX',30)
return 1
"""
CONFIG_KEY = "fraud:config:token"
PREFIX = "{" + CONFIG_KEY + "}:"
RELEASE = "if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end"


class RedisOnlineStore:
    """Share the Redis pool across tasks. Ingest committed history in event-time order.

    Both histories and the replay receipt share one Redis Cluster hash slot. A receipt
    expires after the retention horizon. The database owns durable transaction identity.
    """

    def __init__(
        self,
        client: Redis,
        *,
        schema_hash: str = SCHEMA_HASH,
        timeout_ms: int = 50,
        failure_threshold: int = 5,
        recovery_timeout_sec: float = 5.0,
        io: VelocityIO | None = None,
        queue: tuple[float, float, float] | None = None,
    ) -> None:
        self.io = io
        self.queue = queue
        self.breaker = CircuitBreaker(timeout_ms, failure_threshold, recovery_timeout_sec)
        spec = load_feature_spec(schema_hash)
        self._columns = spec.model_columns
        self._windows = (spec.hour * MICROS, spec.day * MICROS, spec.week * MICROS, spec.std_floor)
        source = Path(__file__).with_name("sliding_window.lua").read_text(encoding="utf-8")
        # redis-py retries EVALSHA after SCRIPT LOAD on NOSCRIPT.
        self._client = client
        self._script = client.register_script(source)
        self._cas = client.register_script(CAS)

    def neutral(self):
        return dict.fromkeys(self._columns, 0.0)

    async def velocity(self, **kwargs):
        operation = self.breaker.call(self.lookup, **kwargs)
        return await self.io.run(operation) if self.io else await operation

    async def publish(self, token, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Expected non-negative config epoch")
        try:
            operation = self._cas(keys=[CONFIG_KEY], args=[str(epoch), token])
            return bool(await (self.io.run(operation) if self.io else operation))
        except (RedisError, OSError, TimeoutError):
            logger.warning("config_publish_unavailable")
            return False

    async def release(self, card, owner):
        try:
            operation = self._client.execute_command("EVAL", RELEASE, 1, PREFIX + "lease:" + card, owner)
            await (self.io.run(operation) if self.io else operation)
        except (RedisError, OSError, TimeoutError):
            logger.warning("lease_release_unavailable")

    async def warm_pool(self, count):
        """Hold the sockets until the end so the first burst avoids simultaneous TCP handshakes."""
        pool = self._client.connection_pool
        sockets = []
        try:
            for _ in range(count):
                sockets.append(await pool.get_connection())
        except (RedisError, OSError, TimeoutError):
            logger.warning("velocity_pool_cold")
        finally:
            for connection in sockets:
                await pool.release(connection)

    async def preload(self) -> None:
        for script in (self._script, self._cas):
            operation = self._client.script_load(script.script)
            await (self.io.run(operation) if self.io else operation)

    async def lookup(
        self,
        *,
        external_tx_id: str,
        tx_ts: Decimal | float,
        amount: Decimal | float,
        card_uid: str,
        device_id: str | None = None,
        P_emaildomain: str | None = None,
        addr1: int | None = None,
        read_only: bool = False,
        check_projection: bool = False,
        decision: str | None = None,
        repair: bool = False,
        owner: str | None = None,
    ) -> dict:
        device = "" if device_id is None else device_id
        if not all(isinstance(key, str) and KEY.fullmatch(key) for key in (external_tx_id, card_uid)):
            raise ValueError("Invalid external_tx_id or card_uid")
        if not isinstance(device, str) or (device and not KEY.fullmatch(device)):
            raise ValueError("Invalid device_id")
        if not isinstance(read_only, bool):
            raise TypeError("read_only must be a boolean")
        timestamp = _units(tx_ts, MICROS, 9_007_199_254)
        cents = _units(amount, 100, 1_000_000)
        keys = [PREFIX + "card:" + card_uid, PREFIX + "device:" + device, PREFIX + "seen:" + external_tx_id]
        mail = email_key(P_emaildomain, addr1)
        token = sha256(mail.encode("utf-8")).hexdigest() if mail else ""
        keys.extend([PREFIX + "email:" + token, PREFIX + "review_queue", CONFIG_KEY])
        args: list[str | int | float] = [
            external_tx_id,
            card_uid,
            device,
            timestamp,
            cents,
            *self._windows,
            int(read_only),
            token,
            EDGE_CAP,
        ]
        if self.queue is not None and (read_only or decision is not None):
            args.extend([*self.queue, int(decision == "REVIEW")])
        if owner:
            keys.append(PREFIX + "lease:" + card_uid)
            args.extend([""] * (16 - len(args)))
            args.append(owner)
        if repair:
            args.extend([""] * (17 - len(args)))
            args.append(1)
        result = await self._script(keys=keys, args=args)
        if len(result) == 1:
            return {"_busy": True}
        mask = int(result[17]) if read_only and check_projection else 0
        result[2] /= 100
        result[3] /= 100
        fields = dict(zip(self._columns, result[:11], strict=True))
        return {
            **({"_queue_lambda": float(result[16])} if read_only and self.queue is not None else {}),
            **(
                {"_card_week": result[14], "_email_day": result[15], "_cap_mask": mask, "cap_hit": int(bool(mask))}
                if check_projection
                else {}
            ),
            **(
                {"_config_token": result[18].decode("utf-8"), "_config_epoch": int(result[19])}
                if read_only and check_projection
                else {}
            ),
            **fields,
            **({"_repaired": bool(result[16])} if repair else {}),
            "card_amt_sum_24h": fields["card_amount_sum_24h"],
            "card_amt_mean_7d": float(result[11]),
            "card_amt_zscore_7d": float(result[12]),
            "time_since_last_tx_sec": float(result[13]),
            "device_unique_cards_24h": fields["device_distinct_cards_24h"],
        }
