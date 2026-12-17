"""IEEE-CIS research prefix only. Run from root with python -m ml.src.v3_apex.features_v3.

Redis Lua design (not deployed): time-index each window with a ZSET keyed by
event ID, keep cents, Welford moments, counts and edge multiplicities in HASHes.
Queue equal-time events until the watermark advances. Move labels from a pending
ZSET into the mature window only at age >=30d and expire at age >60d. A real
feed must also verify label availability. Deduplicate by event ID. Each edge
touches O(1) hash fields and costs O(log N) per sorted-set insert/removal.
Bound cleanup batches and finish them before serving a snapshot after a long gap.
"""

import hashlib
import io
import json
import math
from collections import deque
from itertools import groupby, islice
from time import perf_counter
from typing import NamedTuple

import duckdb
import numpy as np
import psutil
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from ml.src.evaluate_policy_v1_1 import BOUNDS, CONFIG
from shared.feature_spec import ROOT, load_feature_spec

N, _, _, STOP, START = BOUNDS["ieee-cis"]
GAP = CONFIG["embargo_sec"]["ieee-cis"]
DAY = 86400
MONTH = 30 * DAY
PRIOR = 0.03  # fixed ex ante, never estimated from future or expired labels
WORK = ROOT / "ml/artifacts/v30_research"
TABLE = WORK / "features_v3.parquet"
GROUPS = {
    "G0": tuple(load_feature_spec().contract["x-model-feature-order"][:12]),
    "G1": (
        "amt_log1p",
        "amt_decimal_cents",
        "is_round_amt",
        "amt_ratio_card_30d",
        "amt_zscore_card_30d",
        "amt_ratio_last_tx",
    ),
    "G2": ("log_secs_since_last_card_tx", "velocity_accel_1h_vs_24h", "is_novel_card_product", "is_novel_card_addr"),
    "G3": ("card_addr_tx_24h", "email_product_tx_24h", "card_product_distinct_24h", "valid_device_distinct_cards_24h"),
    "G4": ("matured_addr_fraud_rate_30d_60d", "matured_card1_fraud_rate_30d_60d"),
}
COLUMNS = tuple(name for group in GROUPS.values() for name in group)


class Event(NamedTuple):
    ts: int
    tx_id: int
    label: int
    cents: int
    product: str
    card1: int
    addr: int | None
    email: str | None
    device: str | None
    raw: float | None = None

    @property
    def card(self):
        return self.card1, self.addr

    @property
    def mail_product(self):
        domain = (self.email or "").strip().lower()
        if domain and domain.isascii() and self.addr is not None:
            return domain, self.addr, self.product
        return None


def bump(counts, key, delta):
    value = counts.get(key, 0) + delta
    if value:
        counts[key] = value
    else:
        counts.pop(key, None)
    return value


class Velocity:
    def __init__(self, length):
        self.length = length
        self.events: deque[Event] = deque()
        self.count = {}
        self.cents = {}
        self.device = {}
        self.links = {}
        self.distinct = {}

    def update(self, e, delta):
        card = e.card
        bump(self.count, card, delta)
        bump(self.cents, card, delta * e.cents)
        if e.device:
            bump(self.device, e.device, delta)
        if self.length == DAY:
            links = [(0, card, e.product)]
            if e.device:
                links.extend(((1, e.device, card), (2, e.device, e.card1)))
            for kind, key, target in links:
                n = bump(self.links, (kind, key, target), delta)
                if n == (1 if delta > 0 else 0):
                    bump(self.distinct, (kind, key), delta)
            if e.mail_product is not None:
                bump(self.links, e.mail_product, delta)

    def expire(self, ts):
        while self.events and self.events[0].ts < ts - self.length:
            self.update(self.events.popleft(), -1)

    def add(self, e):
        self.events.append(e)
        self.update(e, 1)


class History:
    """One visit per timestamp bucket. The 30-day boundary belongs to both windows."""

    def __init__(self):
        self.hour = Velocity(3600)
        self.day = Velocity(DAY)
        self.recent: deque[Event] = deque()
        self.pending: deque[Event] = deque()
        self.mature: deque[Event] = deque()
        self.moments = {}
        self.last = {}
        self.bin_count = {}
        self.products = {}
        self.addresses = {}
        self.risk = {}

    def roll(self, e, delta):
        # Reversible Welford update in integer-cent units (population variance).
        n, mean, m2 = self.moments.get(e.card, (0, 0.0, 0.0))
        n += delta
        if n:
            diff = e.cents - mean
            mean += delta * diff / n
            m2 += delta * diff * (e.cents - mean)
            self.moments[e.card] = n, mean, max(0.0, m2) if n > 1 else 0.0
        else:
            del self.moments[e.card]
        bump(self.bin_count, e.card1, delta)
        bump(self.products, (e.card, e.product), delta)
        if e.addr is not None:
            bump(self.addresses, e.card, delta)

    def label_update(self, e, delta):
        for key in (("addr", e.addr), ("card1", e.card1)):
            if key[1] is not None:
                n, fraud = self.risk.get(key, (0, 0))
                if n + delta:
                    self.risk[key] = n + delta, fraud + delta * e.label
                else:
                    del self.risk[key]

    def rate(self, key):
        n, fraud = self.risk.get(key, (0, 0))
        return (fraud + PRIOR * 10.0) / (n + 10.0)

    def advance(self, ts):
        self.hour.expire(ts)
        self.day.expire(ts)
        while self.recent and self.recent[0].ts < ts - MONTH:
            self.roll(self.recent.popleft(), -1)
        while self.pending and self.pending[0].ts <= ts - MONTH:
            e = self.pending.popleft()
            self.label_update(e, 1)
            self.mature.append(e)
        while self.mature and self.mature[0].ts < ts - 2 * MONTH:
            self.label_update(self.mature.popleft(), -1)

    def add(self, e):
        self.hour.add(e)
        self.day.add(e)
        self.roll(e, 1)
        self.recent.append(e)
        self.pending.append(e)
        self.last[e.card] = e

    def vector(self, e, product, domain):
        hour, day, card = self.hour, self.day, e.card
        h, d = hour.count.get(card, 0), day.count.get(card, 0)
        n, mean, m2 = self.moments.get(card, (0, 0.0, 0.0))
        last = self.last.get(card)
        # Only address novelty is relative to the BIN. Using (card1, addr1) here would
        # make an unseen address impossible for a returning entity.
        returning = e.card1 in self.bin_count
        return (
            e.cents / 100,
            product,
            e.card1,
            -1 if e.addr is None else e.addr,
            domain,
            h,
            d,
            hour.cents.get(card, 0) / 100,
            day.cents.get(card, 0) / 100,
            hour.device.get(e.device, 0),
            day.device.get(e.device, 0),
            day.distinct.get((1, e.device), 0),
            math.log1p(e.cents / 100),
            (e.cents % 100) / 100,
            e.cents % 100 == 0,
            e.cents / max(mean, 1.0) if n else 0.0,
            (e.cents - mean) / max(math.sqrt(m2 / n), 1.0) if n >= 2 else 0.0,
            e.cents / max(last.cents, 1) if last else 0.0,
            math.log1p(e.ts - last.ts) if last else -1.0,
            h / (d / 24.0 + 0.1),
            n > 0 and (card, e.product) not in self.products,
            returning and e.addr is not None and card not in self.addresses,
            d if e.addr is not None else 0,
            day.links.get(e.mail_product, 0),
            day.distinct.get((0, card), 0),
            day.distinct.get((2, e.device), 0),
            self.rate(("addr", e.addr)),
            self.rate(("card1", e.card1)),
        )


def features(events, *, _full_extra=None):
    """Causal first-seen category IDs. Fit the sorted G0 vocabulary per Train_k in pruning."""
    result = np.empty((len(events), len(COLUMNS)), dtype=np.float32)
    state = History()
    products: dict[str, int] = {}
    domains: dict[str, int] = {}
    previous = -1
    i = 0
    update_extra = apex_writer(_full_extra) if _full_extra is not None else None
    for ts, peers in groupby(events, key=lambda e: e.ts):
        if ts <= previous or (ts >= START and update_extra is None):
            raise ValueError("Expected ordered development events")
        previous = ts
        state.advance(ts)
        batch = list(peers)
        for e in batch:
            product = products.setdefault(e.product, len(products))
            domain = domains.setdefault(e.email, len(domains)) if e.email else -1
            result[i] = state.vector(e, product, domain)
            i += 1
        if update_extra is not None:
            update_extra(ts, batch)
        for e in batch:
            state.add(e)
    if not np.isfinite(result).all():
        raise ValueError("Invalid feature values")
    return result, {"ProductCD": products, "P_emaildomain": domains}


def prefix_buffers(root, *, _full=False):
    """Bound CSV inputs before DuckDB sniffing. Only read identity payloads for prefix IDs."""
    tx = io.BytesIO()
    with (root / "train_transaction.csv").open("rb") as source:
        header = source.readline().decode("utf-8").split(",")
        width = header.index("P_emaildomain") + 1
        tx.write((",".join(header[:width]) + "\n").encode("utf-8"))
        last = None
        for line in islice(source, 590540 if _full else N):
            # These leading IEEE-CIS columns have no quoted delimiters or embedded newlines.
            fields = line.split(b",", width)[:width]
            uid = int(fields[0])
            if (last is not None and uid != last + 1) or (not _full and int(fields[2]) >= START):
                raise ValueError("Unexpected transaction prefix")
            last = uid
            tx.write(b",".join(fields) + b"\n")
    if last is None:
        raise ValueError("Empty prefix")
    ids = io.BytesIO()
    with (root / "train_identity.csv").open("rb") as source:
        heading = source.readline()
        if not heading.startswith(b"TransactionID,"):
            raise ValueError("Expected TransactionID index")
        ids.write(heading)
        prev = -1
        while prev < last:
            key = source.read(len(str(last)) + 1)
            if not key:
                break
            if key[-1:] != b"," or int(key[:-1]) <= prev:
                raise ValueError("Expected sorted fixed-width identity IDs")
            prev = int(key[:-1])
            if prev > last:
                break
            ids.write(key)
            ids.write(source.readline())
    tx.seek(0)
    ids.seek(0)
    return tx, ids


def development():
    return _events(False)


def sealed_pass():
    """Consume the receipt before opening either full CSV. Crashes cannot reissue a score."""
    from ml.src.v3_apex.select_v3 import verify_lock

    lock = verify_lock(WORK)
    with (WORK / "consumed.txt").open("x", encoding="utf-8") as marker:
        marker.write(lock["validation_lock_sha256"])
    events = _events(True)
    extra = np.empty((len(events), 6), dtype="f")
    matrix, _ = features(events, _full_extra=extra)
    gate = pq.read_table(TABLE)
    common = np.column_stack([gate[k].to_numpy() for k in COLUMNS])
    diff = float(abs(matrix[:N] - common).max())
    if diff != 0 or not np.array_equal(extra[:N], np.load(WORK / "fx.npy")):
        raise ValueError(f"Prefix parity violation {diff}")
    for attr, col in (("tx_id", "transaction_id"), ("ts", "tx_ts"), ("label", "label"), ("cents", "amount_cents")):
        np.testing.assert_array_equal([getattr(e, attr) for e in events[:N]], gate[col].to_numpy())
    return events[N:], np.column_stack([matrix[N:, :18], extra[N:]]), diff


def _events(full):
    tx, ids = prefix_buffers(ROOT / "ml/data/raw/ieee-cis", _full=full)
    with duckdb.connect(config={"threads": 4, "memory_limit": "1GB", "temp_directory": str(WORK)}) as db:
        transactions = db.read_csv(tx, header=True, all_varchar=True, encoding="utf-8")
        transactions.create_view("tx")
        identities = db.read_csv(ids, header=True, all_varchar=True, encoding="utf-8")
        identities.create_view("ids")
        rows = db.sql("""
            SELECT TransactionDT::INT AS ts, TransactionID::INT AS tx_id, isFraud::INT AS label,
                   (TransactionAmt::DECIMAL(12,4)::DECIMAL(9,2) * 100)::INT AS cents,
                   ProductCD, card1::INT, addr1::INT, P_emaildomain, sha256(nullif(DeviceInfo, '')), TransactionAmt::DOUBLE
            FROM tx LEFT JOIN ids USING (TransactionID) ORDER BY ts, tx_id
        """).fetchall()
    if full:
        if len(rows) != 590540 or rows[N][0] != START or rows[N - 1][0] >= START:
            raise ValueError("Incorrect sealed boundary")
    elif len(rows) != N or rows[-1][0] >= START:
        raise ValueError("Expected complete development prefix only")
    return [Event(*r) for r in rows]


def build():
    start = perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    events = development()
    loaded = perf_counter()
    matrix, categories = features(events)
    computed = perf_counter()
    table = pa.table(
        {
            "tx_ts": pa.array([e.ts for e in events], type=pa.int64()),
            "transaction_id": pa.array([e.tx_id for e in events], type=pa.int64()),
            "label": pa.array([e.label for e in events], type=pa.int8()),
            "amount_cents": pa.array([e.cents for e in events], type=pa.int64()),
            **{name: pa.array(matrix[:, i]) for i, name in enumerate(COLUMNS)},
        }
    )
    meta = {"categories": categories, "groups": GROUPS, "prior": PRIOR, "start": START}
    tmp = TABLE.with_suffix(".tmp")
    pq.write_table(table.replace_schema_metadata({"gate_a": json.dumps(meta)}), tmp)
    tmp.replace(TABLE)
    done = perf_counter()
    peak = psutil.Process().memory_info()._asdict().get("peak_wset")
    print(
        json.dumps(
            {
                "rows": len(events),
                "last_ts": events[-1].ts,
                "width": len(COLUMNS),
                "read_s": loaded - start,
                "features_s": computed - loaded,
                "build_s": done - start,
                "peak_bytes": peak,
                "bytes": TABLE.stat().st_size,
                "sha256": hashlib.sha256(TABLE.read_bytes()).hexdigest(),
            }
        ),
        flush=True,
    )


FX = (
    "is_foreign_fx_amt",
    "amt_cents_int",
    "amt_frac_precision",
    "amt_ratio_card1_30d",
    "amt_zscore_card1_30d",
    "amt_ratio_product_30d",
)
APEX_COLUMNS = COLUMNS[:18] + FX
PACKS = {
    15: APEX_COLUMNS[:15],
    17: APEX_COLUMNS[:15] + FX[:2],
    18: APEX_COLUMNS[:18],
    21: APEX_COLUMNS[:21],
    24: APEX_COLUMNS,
}


def apex(events):
    """FX uses original USD precision, never the rounded policy amount."""
    out = np.empty((len(events), 6), dtype=np.float32)
    batch_update = apex_writer(out)
    for ts, peers in groupby(events, key=lambda e: e.ts):
        batch_update(ts, list(peers))
    return out


def apex_writer(out):
    moments: dict = {}
    q: deque[Event] = deque()

    def amount(e):
        return e.raw if e.raw is not None else e.cents / 100

    def update(e, sign):
        for k in (e.card1, e.product):
            n, mean, m2 = moments.get(k, (0, 0.0, 0.0))
            n += sign
            if n:
                diff = amount(e) - mean
                mean += sign * diff / n
                m2 += sign * diff * (amount(e) - mean)
                moments[k] = n, mean, max(0.0, m2) if n > 1 else 0.0
            else:
                del moments[k]

    i = 0
    previous = -1

    def batch_update(ts, batch):
        nonlocal previous, i
        if ts <= previous:
            raise ValueError("Out of order")
        previous = ts
        while q and q[0].ts < ts - MONTH:
            update(q.popleft(), -1)
        for e in batch:
            a = amount(e)
            fx = abs(a * 100 - round(a * 100)) >= 1e-3
            cents = round((a - math.floor(a)) * 100) % 100
            n, mean, m2 = moments.get(e.card1, (0, 0.0, 0.0))
            m, avg, _ = moments.get(e.product, (0, 0.0, 0.0))
            out[i] = (
                fx,
                cents,
                2 if fx else int(cents != 0),
                a / max(mean, 0.01) if n else 0,
                (a - mean) / max(math.sqrt(m2 / n), 0.01) if n >= 2 else 0,
                a / max(avg, 0.01) if m else 0,
            )
            i += 1
        for e in batch:
            q.append(e)
            update(e, 1)

    return batch_update


if __name__ == "__main__":
    build()
