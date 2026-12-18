"""Bounded HTTP load client. The coordinator streams this source into an isolated container."""

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from http.client import HTTPConnection, HTTPException
from threading import Barrier


def percentile(values, q):
    if not values:
        return None
    position = (len(values) - 1) * q
    low = int(position)
    return round(values[low] + (values[math.ceil(position)] - values[low]) * (position - low), 4)


def stats(rows, elapsed):
    times = sorted(ms for _, ms, code, _ in rows if code == 200)
    shed = sum(code == 503 for _, _, code, _ in rows)
    failures = sum(code == 500 for _, _, code, _ in rows)
    return {
        "attempts": len(rows),
        "ok": len(times),
        "503": shed,
        "500": failures,
        "other": len(rows) - len(times) - shed - failures,
        "degraded": sum(r[3] for r in rows),
        "goodput": round(len(times) / elapsed, 4),
        **{f"p{q}": percentile(times, q / 100) for q in (50, 95, 99)},
    }


def summary(rows, elapsed):
    out = stats(rows, elapsed)
    groups = [[] for _ in range(math.ceil(elapsed / 30))]
    for row in rows:
        groups[min(int(row[0] // 30), len(groups) - 1)].append(row)
    windows = [stats(group, min(30, elapsed - i * 30)) for i, group in enumerate(groups)]
    out["buckets"] = windows
    out["drift_pct"] = {
        key: round(100 * (windows[-1][key] / windows[0][key] - 1), 3)
        if windows[0][key] and windows[-1][key] is not None
        else None
        for key in ("p50", "p95", "p99")
    }
    return out


def payload(label, i):
    key = f"{label}-{i}"
    amount = (120, 250, 1500)[i % 3] if label.startswith("disk-") else 250
    body = {
        "external_tx_id": key,
        "card_uid": "card_" + key,
        "amount": amount,
        "tx_timestamp": "2026-12-01T11:00:00Z",
        "features": {"TransactionAmt": amount, "ProductCD": "W", "card1": 2001, "addr1": 110},
    }
    if label.startswith("disk-"):
        body["features"]["P_emaildomain"] = "gmail.com"
    if label in ("h18", "h19"):
        delay = 1 + (i // 10 * 37) % 120 if label == "h18" and i % 10 == 9 else 0
        body["tx_timestamp"] = (datetime(2026, 12, 1, 11, tzinfo=UTC) + timedelta(seconds=i - delay)).isoformat()
        if label == "h18":
            body["card_uid"] = f"late-{i % 8}"
        else:
            body["device_id"] = "shared"
    return key, json.dumps(body)


def post(conn, label, i, close_conn=False):
    key, data = payload(label, i)
    start = time.monotonic()
    try:
        headers = {"Content-Type": "application/json", "Idempotency-Key": key}
        if close_conn:
            headers["Connection"] = "close"
        conn.request("POST", "/v1/scoring", data, headers)
        response = conn.getresponse()
        content = response.read()
        status = response.status
        header = response.getheader("X-Fraud-Degraded-Mode")
        if status == 503 and response.getheader("Retry-After") != "1":
            status = 0
        if status == 200 and (not json.loads(content).get("transaction_id") or header not in ("true", "false")):
            status = 0
        return (time.monotonic() - start) * 1000, status, header == "true", content
    except (OSError, HTTPException, ValueError):
        conn.close()
        return (time.monotonic() - start) * 1000, 0, False, b""
    finally:
        if close_conn:
            conn.close()


def traffic(label, count, concurrency, rate=0, duration=0, warmup=0, close_conn=False):
    connections = [HTTPConnection("backend", 8000, timeout=12) for _ in range(concurrency)]
    originals = {}

    def phase(name, n, seconds):
        start = time.monotonic()

        def lane(k):
            records = []
            for i in range(k, n, concurrency):
                if rate:
                    time.sleep(max(0, start + i / rate - time.monotonic()))
                elapsed = time.monotonic() - start
                if seconds and elapsed >= seconds:
                    break
                ms, status, degraded, content = post(connections[k], name, i, close_conn)
                records.append((elapsed, ms, status, degraded))
                if label == "h18":
                    originals[i] = content
            return records

        rows = [r for batch in pool.map(lane, range(concurrency)) for r in batch]
        actual = time.monotonic() - start
        if seconds and actual < seconds:
            time.sleep(seconds - actual)
        report = summary(rows, seconds or actual)
        report["elapsed"] = round(max(seconds, actual), 4)
        report["goodput"] = round(report["ok"] / max(seconds, actual), 4)
        return report

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            warm = phase(label + "-warm", warmup * rate if rate else warmup, warmup if rate else 0) if warmup else None
            result = phase(label + "-load" if label.startswith("disk-") else label, count, duration)
            result["warm"] = warm
            if label == "h18":
                retries = [post(connections[0], label, i) for i in range(0, 1000, 20)]
                ready = Barrier(20, timeout=10)
                with ThreadPoolExecutor(max_workers=20) as retry_pool:

                    def repeat(_):
                        conn = HTTPConnection("backend", 8000, timeout=12)
                        try:
                            ready.wait()
                            return post(conn, label, 999)
                        finally:
                            conn.close()

                    retries.extend(retry_pool.map(repeat, range(20)))
                result["identical_retries"] = sum(
                    r[1] == 200 and r[3] == originals[i]
                    for i, r in zip([*range(0, 1000, 20), *([999] * 20)], retries, strict=True)
                )
                result["retry_500"] = sum(r[1] == 500 for r in retries)
            return result
    finally:
        for conn in connections:
            conn.close()
