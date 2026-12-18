"""Independent as-of oracle, bounded queues and development source checks."""

import hashlib
import math
import sys
from dataclasses import fields, replace

import numpy as np
import pytest

from ml.src import delayed_feedback as df
from ml.src import streaming_entity_graph as graph


def test_keys():
    assert graph.entity_keys(2, 17, "Phone", " Gmail.Com ") == (
        "card_2_addr_17",
        hashlib.sha256(b"Phone").hexdigest(),
        "gmail.com|17",
    )
    assert graph.entity_keys(2, None, "", "gmail.com") == ("card_2_addr_missing", None, None)
    assert graph.entity_keys(2, 17, None, " ") == ("card_2_addr_17", None, None)
    assert graph.entity_keys(2, 17, "phone", "a")[1] != graph.entity_keys(2, 17, "Phone", "a")[1]
    assert graph.entity_keys(2, 17, None, "é.fr")[2] is None


def sample():
    return [
        graph.Message(
            i, t, f"c{i % 11}", None if i % 5 == 0 else f"d{i % 3}", None if i % 7 == 0 else f"e{i % 4}", 10.0 + i
        )
        for i, t in enumerate([0, 1, 2, 518400, 518401, 518402] + [604801 + i // 9 for i in range(90)])
    ]


def oracle(events, target, window):
    """Scan the complete past independently for each query. No queue or fanout truncation."""
    past = [e for e in events if target.ts - window <= e.ts < target.ts]
    peers = set()
    degree = 0
    for attr in ("device", "email"):
        key = getattr(target, attr)
        if key is not None:
            matches = [e for e in past if getattr(e, attr) == key]
            degree = max(degree, len({e.card for e in matches}))
            peers.update(e for e in matches if e.card != target.card)
    latest = [
        max((e for e in peers if e.card == card), key=lambda e: (e.ts, e.uid)) for card in {e.card for e in peers}
    ]
    mass = math.fsum(math.exp((e.ts - target.ts) / window) for e in latest)
    risk = math.fsum(math.exp((e.ts - target.ts) / window) * e.amount / (100 + e.amount) for e in latest)
    return len(latest), mass, risk / mass if mass else 0.0, degree


def oracle_error():
    stream = sample()
    rows, _ = graph.replay(stream, graph.config(), batch_size=7)
    expected = np.array([[v for w in (86400, 604800) for v in oracle(stream, e, w)] for e in stream])
    return float(np.max(np.abs(rows[:, graph.TWO_HOP] - expected)))


def test_oracle_and_peer_invariance():
    assert oracle_error() < 1e-12
    events = sample()
    cfg = graph.config()
    reference, _ = graph.replay(events, cfg, batch_size=1)
    for batch in (7, 50, len(events)):
        actual, _ = graph.replay(events, cfg, batch_size=batch)
        assert actual.tobytes() == reference.tobytes()
    # Index 6 and index 7 are peers. Index 15 is exactly one second later.
    for i in (7, 15):
        changed = events.copy()
        changed[i] = replace(events[i], card="other", device="mutated", email=None, amount=1e6)
        matrix, _ = graph.replay(changed, cfg, batch_size=7)
        assert matrix[6].tobytes() == reference[6].tobytes()
    assert {f.name for f in fields(graph.Message)} == {"uid", "ts", "card", "device", "email", "amount"}


def test_boundaries_and_deduplication():
    events = [
        graph.Message(i, t, card, "device", "email", 50.0)
        for i, (t, card) in enumerate(
            [
                (0, "expired"),
                (1, "week"),
                (518400, "old"),
                (518401, "day"),
                (518402, "day"),
                (604800, "self"),
                (604801, "other"),
                (604801, "self"),
            ]
        )
    ]
    rows, _ = graph.replay(events, graph.config(), batch_size=7)
    assert rows[-1, graph.TWO_HOP][[0, 4]].tolist() == [1, 3]
    missing = [replace(e, device=None, email=None) for e in events]
    assert not graph.replay(missing, graph.config())[0][:, graph.TWO_HOP].any()


def test_capacity_and_order():
    events = [graph.Message(i, i, f"c{i}", "shared", "mail", 1.0) for i in range(505)]
    store = graph.RawMessageStore(graph.config())
    rows = store.process(events)
    store.finish()
    assert store.stats["saturated_events"] == 5
    assert store.stats["capped_fanout_events"] == 248
    assert store.stats["max_edges"] == 500
    assert rows[-1][graph.TWO_HOP][0] == 256
    assert rows[-1][graph.TWO_HOP][3] == 500
    with pytest.raises(ValueError):
        graph.replay(events[::-1], graph.config())
    with pytest.raises(ValueError):
        graph.replay([events[0], events[0]], graph.config())


def test_verified_prefix(monkeypatch):
    monkeypatch.setattr(df, "load_archive", lambda *a, **kw: pytest.fail("Forbidden source"))
    cfg = graph.config()
    with pytest.raises(ValueError):
        graph.load_development_graph_frame({**cfg, "development_sha256": "0" * 64})
    with pytest.raises(ValueError):
        graph.check_partition(501959, 13151880, cfg)
    with pytest.raises(ValueError):
        graph.check_partition(501958, 13151840, cfg)
    frame = graph.load_development_graph_frame(cfg)
    assert frame.attrs["source_rows"] == 501959 and frame.attrs["last_ts"] < 13151880
    assert frame.attrs["device_branch_status"] == "NOT_VERIFIED"
    assert len(frame.columns) == 18 and {"tx_ts", "label", "card1", "addr1", "ProductCD", "P_emaildomain"} <= set(frame)
    assert frame.tx_ts.is_monotonic_increasing and frame.tx_ts.max() < 137 * df.DAY
    messages = list(graph.development_messages(frame.iloc[:1500]))
    assert all(e.device is None for e in messages)
    matrix, _ = graph.replay(messages, cfg)
    assert matrix[:, graph.TWO_HOP].max() > 0
    assert "torch" not in sys.modules
