"""Offline accounting, resource guards, deterministic reporting and lifecycle tests."""

import json
import subprocess

import pytest

from scripts import benchmark_soak as bench
from scripts import resilience_drills as drills
from scripts import soak_client as client


def test_goodput_and_drift():
    rows = [
        (0, 10, 200, False),
        (1, 10, 200, True),
        (2, 1, 503, False),
        (3, 2, 500, False),
        (31, 20, 200, False),
        (33, 4, 503, False),
        (35, 2, 0, False),
    ]
    out = client.summary(rows, 60)
    assert out["goodput"] == 0.05 and out["ok"] == 3
    assert (out["503"], out["500"], out["other"], out["degraded"]) == (2, 1, 1, 1)
    assert out["drift_pct"] == {"p50": 100, "p95": 100, "p99": 100}
    assert [r["ok"] for r in out["buckets"]] == [2, 1]
    assert client.summary([(0, 1, 500, False)], 1)["p95"] is None


def test_projection_limit():
    start = {"redis": 1000000, "lsn": 100, "limit": 384 * 1024**2}
    end = {**start, "redis": 11000000, "lsn": 30000100}
    p = bench.projection(start, end, 10000)
    assert p["bytes_tx"] == 1000 and p["wal_mb_tx"] == 0.003
    assert p["forecast"] == 316000000 and p["safe"]
    assert not bench.projection(start, {**end, "redis": 12000000}, 10000)["safe"]
    for bad in (start, {**end, "limit": 0}, {**end, "lsn": 0}):
        with pytest.raises(ValueError):
            bench.projection(start, bad, 10000)


def test_render_only(tmp_path, monkeypatch):
    data = tmp_path / "metrics.json"
    output = tmp_path / "result.md"
    drive = chr(67) + ":/"
    data.write_text(json.dumps({"pilot": {"note": "measured"}, "host": drive + "forbidden"}), encoding="utf-8")
    monkeypatch.setattr(bench, "REPORT", output)
    monkeypatch.setattr(bench, "docker", lambda *a, **kw: pytest.fail("No Docker during rendering"))
    bench.main(["--render-only", str(data)])
    first = output.read_bytes()
    bench.main(["--render-only", str(data)])
    assert first == output.read_bytes() and drive.encode("utf-8") not in first
    assert b"NOT_VERIFIED" in first and b"SMOKE_VERIFIED" not in first


def test_timeout_and_cleanup(monkeypatch):
    def fake(*args, **kwargs):
        assert 0 < kwargs["timeout"] <= 180
        raise subprocess.TimeoutExpired("probe", kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(subprocess.TimeoutExpired):
        bench.docker({}, "info")
    stack = bench.Stack()
    calls = []
    monkeypatch.setattr(stack, "compose", lambda *a: calls.append(a))
    monkeypatch.setattr(stack, "run", lambda *a: "")
    with pytest.raises(TimeoutError), stack, drills.interrupt(stack, "redis"):
        raise TimeoutError
    assert calls == [("pause", "redis"), ("unpause", "redis"), ("down", "--volumes", "--remove-orphans")]
    assert stack.leftovers == [0, 0, 0]


def test_worker_restart_and_leak_detection(monkeypatch):
    stack = bench.Stack()
    calls = []
    monkeypatch.setattr(stack, "compose", lambda *args: calls.append(args))
    monkeypatch.setattr(stack, "run", lambda *args: "leftover" if args[0] == "volume" else "")
    with pytest.raises(RuntimeError, match="leftover"), stack, drills.interrupt(stack, "stream-consumer", stop=True):
        pass
    assert calls[0:2] == [("stop", "stream-consumer"), ("start", "stream-consumer")]


def test_no_stack_without_capacity_evidence(monkeypatch):
    monkeypatch.setattr(bench, "Stack", lambda: pytest.fail("Unsafe soak started"))
    for data in ({}, {"pilot": {"safe": False}}):
        monkeypatch.setattr(bench, "metrics", lambda path, data=data: data)
        with pytest.raises(SystemExit, match="capacity guard"):
            bench.main(["--out-json", "blocked.json"])


def test_delayed_history_profile():
    from datetime import datetime

    bodies = [json.loads(client.payload("h18", i)[1]) for i in range(1000)]
    baseline = datetime.fromisoformat(bodies[0]["tx_timestamp"])
    delays = [
        i - (datetime.fromisoformat(body["tx_timestamp"]) - baseline).total_seconds() for i, body in enumerate(bodies)
    ]
    assert delays.count(0) == 900
    assert sum(1 <= d <= 120 for d in delays) == 100
    assert len({body["external_tx_id"] for body in bodies}) == 1000


def test_live_mount_checks(monkeypatch):
    stack = bench.Stack()
    mount = {"Destination": "/data", "Type": "volume", "Name": stack.project + "_redis_disk"}
    obj = {
        "Mounts": [mount],
        "HostConfig": {"ReadonlyRootfs": True, "PortBindings": {}},
        "Config": {"User": "999:999"},
        "Image": "redis",
    }
    monkeypatch.setattr(stack, "run", lambda *args: json.dumps([obj]))
    stack.inspect("redis", "test")
    mount["Type"] = "bind"
    with pytest.raises(RuntimeError, match="Unsafe mounts"):
        stack.inspect("redis", "test")
    mount["Type"] = "tmpfs"
    with pytest.raises(RuntimeError, match="Invalid disk"):
        stack.inspect("redis", "test")


def test_long_profiles(monkeypatch):
    monkeypatch.setattr(bench, "metrics", lambda path: {})
    with pytest.raises(SystemExit, match="capacity guard"):
        bench.main(["--out-json", "x.json", "--duration-sec", "1800", "--concurrency", "25", "--warmup-sec", "300", "--target-rps", "100"])
    assert "@(25,1800,100,300),@(50,900,150,60)" in bench.render({})


def test_closed_probe(monkeypatch):
    from unittest.mock import Mock

    conn = Mock()
    response = conn.getresponse.return_value
    response.read.return_value = b'{"transaction_id":"test"}'
    response.status = 200
    response.getheader.return_value = "false"
    monkeypatch.setattr(client, "HTTPConnection", lambda *a, **kw: conn)
    assert client.traffic("healthy", 2, 1, close_conn=True)["ok"] == 2
    assert conn.request.call_args.args[3]["Connection"] == "close"
    assert conn.close.call_count >= 2


def test_breaker_phases():
    def event(name, pid=1):
        return json.dumps({"event": "velocity_" + name, "pid": pid}) + "\n"

    before = event("open") + event("half_open")
    recovered = event("recovered")
    assert drills.breaker(before, recovered, "")["valid"]
    assert not drills.breaker(before + recovered, "", "")["valid"]
    assert not drills.breaker(before, event("recovered", 2), "")["valid"]
    assert not drills.breaker(before, recovered, event("open"))["valid"]
    assert not drills.breaker(event("half_open") + event("open"), recovered, "")["valid"]


def test_soak_verdict():
    phase = {
        "ok": 12000,
        "degraded": 0,
        "500": 0,
        "503": 0,
        "other": 0,
        "goodput": 100,
        "p50": 10,
        "p95": 15,
        "p99": 20,
    }
    sample = {"rss": [1, 2, 3], "redis": 1, "aof": 1, "pending": 0}
    soak = {
        **phase,
        "duration": 120,
        "rate": 100,
        "warmup": 30,
        "concurrency": 25,
        "warm": {**phase, "ok": 3000},
        "start": sample,
        "end": sample,
        "samples": [],
        "buckets": [],
        "drift_pct": {"p95": 0, "p99": 0},
        "drain": dict.fromkeys(["tx", "unique", "predictions", "outbox", "projected", "shadow"], 15000),
    }
    assert "SMOKE_VERIFIED" in bench.render({"soak": soak})
    for change in (
        {"degraded": 1},
        {"warm": {**soak["warm"], "degraded": 1}},
        {"503": 1},
        {"500": 1},
        {"drift_pct": {"p95": 21, "p99": 0}},
        {"drift_pct": {"p95": 0, "p99": -21}},
        {"drain": {**soak["drain"], "projected": 14999}},
    ):
        assert "SMOKE_VERIFIED" not in bench.render({"soak": {**soak, **change}})
    soak.update(
        duration=900,
        rate=150,
        concurrency=50,
        warmup=60,
        ok=135000,
        warm={**phase, "ok": 9000},
        drain=dict.fromkeys(soak["drain"], 144000),
    )
    assert "LONG_HORIZON_VERIFIED" in bench.render({"soak": soak})


def test_docker_error(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 1, stderr="bad sentinel"))
    with pytest.raises(RuntimeError, match="bad sentinel"):
        bench.docker({}, "info")
    with pytest.raises(RuntimeError) as error:
        bench.docker({"FRAUD_POSTGRES_PASSWORD": "sentinel"}, "info")
    assert "sentinel" not in str(error.value) and "***" in str(error.value)
