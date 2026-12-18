"""Event-time, label-free raw messages for offline two-hop entity queries.

The transaction supplies the query keys. Only strictly older messages can
contribute neighbors. Real device links are NOT_VERIFIED on development.
"""

import hashlib
import io
import math
from collections import OrderedDict, deque
from dataclasses import dataclass
from itertools import islice

import duckdb
import numpy as np
import yaml

from ml.src import delayed_feedback as df
from ml.src.offline_feature_store import build_card_uid
from shared.feature_spec import EDGE_CAP, ROOT, email_key, load_feature_spec

SOURCE = ROOT / "ml/data/processed/v20/development.parquet"
DIGEST = "d67f174868b0227af417560cd20ea58373a1d5696f9d23025f8f30095b4ccd9c"
BASE = ("amount", "card_events_day", "card_events_week", "card_mean_week", "card_devices_week", "card_emails_week")
TWO_HOP = slice(len(BASE), len(BASE) + 8)
COLUMNS = (
    BASE
    + tuple(
        f"{name}_{period}" for period in ("day", "week") for name in ("neighbors", "activity", "exposure", "degree")
    )
    + ("device_missing", "email_missing")
)


def config():
    return yaml.safe_load((ROOT / "ml/configs/dfl_causal_graph.yaml").read_text(encoding="utf-8"))


def check_partition(count, last_ts, cfg):
    split = [cfg[k] for k in ("train_days", "calibration_days", "eval_days", "canary_days")]
    if (
        count != 501959
        or not 0 <= last_ts < df.START
        or cfg["holdout_start_sec"] != df.START
        or cfg["psmt_days"] != 30
        or cfg["embargo_sec"] != 259200
        or split != [[0, 42], [75, 89], [122, 137], [140, 152]]
    ):
        raise ValueError("Unexpected development boundary or schedule")


def load_development_graph_frame(cfg):
    """Verify the full file and footer, materialize only the pre-canary research prefix."""
    if cfg["development_sha256"] != DIGEST:
        raise ValueError("Unrecognized source digest")
    data = df.verified_bytes(SOURCE, DIGEST)
    order = load_feature_spec().contract["x-model-feature-order"]
    with duckdb.connect(config={"threads": 1}) as db:
        groups = db.execute(
            "SELECT row_group_num_rows, stats_max_value, stats_min_value, stats_null_count "
            "FROM parquet_metadata(?) WHERE path_in_schema='tx_ts' ORDER BY row_group_id",
            [str(SOURCE)],
        ).fetchall()
        if not groups or any(
            high is None or low is None or int(low) < 0 or nulls != 0 for _, high, low, nulls in groups
        ):
            raise ValueError("Invalid timestamp metadata")
        count = sum(g[0] for g in groups)
        last = max(int(g[1]) for g in groups)
        check_partition(count, last, cfg)
        table = db.read_parquet(io.BytesIO(data))
        if table.columns != ["tx_ts", "label", *order]:
            raise ValueError("Unexpected graph schema")
        stop = cfg["eval_days"][1] * df.DAY
        frame = table.filter(f"tx_ts < {stop}").df()
    if frame.empty or not frame.tx_ts.is_monotonic_increasing or not frame.label.isin([0, 1]).all():
        raise ValueError("Invalid development prefix")
    frame.attrs.update(source_rows=count, last_ts=last, device_branch_status="NOT_VERIFIED")
    return frame


def entity_keys(card1, addr1, device_info, domain):
    device = hashlib.sha256(device_info.encode("utf-8")).hexdigest() if device_info else None
    return build_card_uid(card1, addr1), device, email_key(domain, addr1) or None


@dataclass(frozen=True, slots=True)
class Message:
    uid: int
    ts: int
    card: str
    device: str | None
    email: str | None
    amount: float


def development_messages(frame):
    """Use row position only as a stable tie key. No device reconstruction from aggregates."""
    address = frame.addr1.to_numpy(dtype=int, na_value=-1)
    domain = frame.P_emaildomain.fillna("").to_numpy()
    for i, (t, c, a, d, usd) in enumerate(
        zip(frame.tx_ts, frame.card1, address, domain, frame.TransactionAmt, strict=True)
    ):
        card, device, mail = entity_keys(c, None if a < 0 else int(a), None, d)
        yield Message(i, int(t), card, device, mail, float(usd))


class RawMessageStore:
    """Score peers before commit. Keep the latest 500 edges per typed node."""

    def __init__(self, cfg):
        spec = cfg["graph"]
        self.day, self.week = spec["window_sec"]
        self.limit, self.fanout = spec["edge_limit"], spec["max_fanout"]
        if (self.day, self.week) != (df.DAY, 7 * df.DAY) or self.limit != EDGE_CAP or not 1 <= self.fanout <= 256:
            raise ValueError("Invalid retention limits")
        self.nodes: OrderedDict[tuple[str, str], deque[Message]] = OrderedDict()
        self.pending: dict[int, Message] = {}
        self.clock = -1
        self.closed = False
        self.stats = {"events": 0, "saturated_events": 0, "capped_fanout_events": 0, "max_edges": 0}

    def _history(self, key, t):
        history = self.nodes.get(key)
        if history is None:
            return ()
        while history and history[0].ts < t - self.week:
            history.popleft()
        return history

    def _commit(self):
        for uid in sorted(self.pending):
            e = self.pending[uid]
            saturated = False
            for kind, key in (("card", e.card), ("device", e.device), ("email", e.email)):
                if not key:
                    continue
                node = kind, key
                queue = self.nodes.setdefault(node, deque())
                self.nodes.move_to_end(node)
                saturated |= len(queue) == self.limit
                if len(queue) == self.limit:
                    queue.popleft()
                queue.append(e)
                self.stats["max_edges"] = max(self.stats["max_edges"], len(queue))
            self.stats["saturated_events"] += int(saturated)
        self.pending.clear()

    def _neighbors(self, e, window):
        """Deduplicate on latest (time, uid). Exposure is an amount proxy, never a fraud label."""
        latest: dict[str, Message] = {}
        degree = 0
        for kind, key in (("device", e.device), ("email", e.email)):
            if not key:
                continue
            seen: set[str] = set()
            for prev in reversed(self._history((kind, key), e.ts)):
                if prev.ts < e.ts - window:
                    break
                if prev.card in seen:
                    continue
                seen.add(prev.card)
                if prev.card == e.card:
                    continue
                other = latest.get(prev.card)
                if other is None or (prev.ts, prev.uid) > (other.ts, other.uid):
                    latest[prev.card] = prev
            degree = max(degree, len(seen))
        capped = len(latest) > self.fanout
        peers = latest.values()
        selected = sorted(peers, key=lambda p: (p.ts, p.uid), reverse=True)[: self.fanout] if capped else list(peers)
        weights = [math.exp((p.ts - e.ts) / window) for p in selected]
        mass = math.fsum(weights)
        exposure = math.fsum(w * p.amount / (100 + p.amount) for w, p in zip(weights, selected, strict=True))
        return (len(selected), mass, exposure / mass if mass else 0.0, degree), capped

    def process(self, events):
        rows = []
        for e in events:
            if (
                self.closed
                or not isinstance(e, Message)
                or not e.card
                or e.ts < 0
                or e.ts < self.clock
                or not 0 <= e.amount < math.inf
            ):
                raise ValueError("Invalid or late message")
            if e.ts != self.clock:
                self._commit()
                self.clock = e.ts
                while self.nodes:
                    oldest = next(iter(self.nodes.values()))
                    if oldest and oldest[-1].ts >= e.ts - self.week:
                        break
                    self.nodes.popitem(last=False)
            if e.uid in self.pending:
                raise ValueError("Duplicate peer key")
            prior = self._history(("card", e.card), e.ts)
            base = (
                e.amount,
                sum(p.ts >= e.ts - self.day for p in prior),
                len(prior),
                math.fsum(p.amount for p in prior) / max(1, len(prior)),
                len({p.device for p in prior if p.device}),
                len({p.email for p in prior if p.email}),
            )
            day, c1 = self._neighbors(e, self.day)
            week, c2 = self._neighbors(e, self.week)
            rows.append((*base, *day, *week, int(not e.device), int(not e.email)))
            self.pending[e.uid] = e
            self.stats["events"] += 1
            self.stats["capped_fanout_events"] += int(c1 or c2)
        return rows

    def finish(self):
        self._commit()
        self.closed = True


def replay(events, cfg, *, batch_size=1024):
    if batch_size < 1:
        raise ValueError("Invalid batch size")
    store = RawMessageStore(cfg)
    stream = iter(events)
    chunks = []
    while batch := list(islice(stream, batch_size)):
        chunks.append(np.asarray(store.process(batch), dtype=float))
    store.finish()
    return np.vstack(chunks) if chunks else np.empty((0, len(COLUMNS))), store.stats
