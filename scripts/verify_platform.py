"""Disposable release smoke. Credentials exist only for this Compose project."""

import asyncio
import json
import os
import secrets
import subprocess
import time
import uuid
from http.client import HTTPConnection
from pathlib import Path


def payload(key):
    return {
        "external_tx_id": key,
        "card_uid": key,
        "amount": 120,
        "features": {"TransactionAmt": 120, "ProductCD": "W", "card1": 2001, "addr1": 110},
        "tx_timestamp": "2026-12-01T11:00:00Z",
    }


def request(method, path, expected, data=None, headers=None):
    conn = HTTPConnection("127.0.0.1", 8000, timeout=10)
    try:
        conn.request(
            method,
            "/v1/" + path,
            json.dumps(data) if data else None,
            {"Content-Type": "application/json", **(headers or {})},
        )
        reply = conn.getresponse()
        body = json.loads(reply.read())
        if path == "scoring":
            assert set(body) == {
                "transaction_id",
                "decision",
                "model_version",
                "schema_hash",
                "latency_ms",
                "calibrated_prob",
            }
            assert not any(
                field in key.lower().replace("-", "_")
                for key in reply.headers
                for field in ("is_explored", "logged_propensity", "raw_decision")
            )
        if reply.status != expected:
            raise RuntimeError(f"{method} {path} expected {expected}, received {reply.status}")
        return body, reply.getheader("traceparent")
    finally:
        conn.close()


def authorized(method, path, data=None):
    request(method, path, 401, data)
    request(method, path, 403, data, {"X-Admin-Token": "invalid"})
    result, _ = request(method, path, 200, data, {"X-Admin-Token": os.environ["FRAUD_ADMIN_TOKEN"]})
    print(method, path, "401 403 200")
    return result


def smoke():
    rule = authorized("GET", "rules")[0]
    assert authorized("PUT", "rules/" + rule["rule_id"], rule) == rule
    models, _ = request("GET", "models", 200)
    shadow = next(m["model_version"] for m in models if m["state"] == "CHALLENGER")
    request("POST", f"models/{shadow}/promote", 409, headers={"X-Admin-Token": os.environ["FRAUD_ADMIN_TOKEN"]})
    print("HOLD", shadow, "409")
    parent = f"00-{uuid.uuid4().hex}-{secrets.token_hex(8)}-01"
    body, trace = request("POST", "scoring", 200, payload("e2e"), {"Idempotency-Key": "e2e", "traceparent": parent})
    assert trace[:36] == parent[:36] and trace != parent and body["model_version"].startswith("v1.2.0-")
    print("HTTP", trace)


def check_legacy_filters(payload, expected):
    """Both v2.2.1 readers exclude exactly the same two private keys."""
    replay = {k: v for k, v in payload.items() if k not in ("_policy", "_shadow")}
    wire = {k: v for k, v in payload.items() if k not in ("_policy", "_shadow")}
    if replay != expected or wire != expected:
        raise ValueError("Unexpected legacy outbox fields")
    return wire


def migration_roundtrip(compose, sql):
    def migrate(action, target, revision):
        compose("run", "--rm", "--no-deps", "backend", "alembic", "-c", "backend/alembic.ini", action, target)
        current = sql("SELECT version_num FROM alembic_version")
        assert current.startswith(revision)
        print("alembic", action, target, "exit=0", current, flush=True)

    base = "0009_outbox_isolated_columns"
    head = "0010_outbox_pending_age"
    migrate("upgrade", base, base)
    migrate("downgrade", "0007_config_epoch_sequence", "0007_")
    # Seed a PR-17 shaped outbox at the expanded schema boundary on this disposable DB.
    sql("""WITH tx AS (
        INSERT INTO transactions(id,external_tx_id,idempotency_key,card_uid,amount,tx_timestamp)
        VALUES(gen_random_uuid(),'migration-probe','migration-probe','migration-probe',1,now()) RETURNING id
    ) INSERT INTO scoring_outbox(transaction_id,request_hash,payload)
      SELECT id,repeat('a',64),'{"decision":"REVIEW","_policy":{},"_traceparent":"probe","_chronon_snapshot":{"check":1}}'::jsonb
      FROM tx""")
    migrate("upgrade", base, base)
    assert (
        sql("""SELECT traceparent,chronon_snapshot->>'check',payload='{"decision":"REVIEW","_policy":{}}'::jsonb
                  FROM scoring_outbox""")
        == "probe|1|t"
    )
    valid = """SELECT indisvalid AND indisready FROM pg_index
               WHERE indexrelid=to_regclass('ix_scoring_pending_created_at')"""
    migrate("upgrade", head, head)
    assert sql(valid) == "t"
    migrate("downgrade", base, base)
    assert sql("SELECT to_regclass('ix_scoring_pending_created_at') IS NULL") == "t"
    assert sql("SELECT traceparent,chronon_snapshot->>'check' FROM scoring_outbox") == "probe|1"
    migrate("upgrade", "head", head)
    assert sql(valid) == "t"
    print("0010 concurrent index roundtrip PASS", flush=True)
    sql("""DELETE FROM scoring_outbox WHERE transaction_id IN (SELECT id FROM transactions WHERE external_tx_id='migration-probe');
           DELETE FROM transactions WHERE external_tx_id='migration-probe'""")
    print("0009 private columns backfill PASS", flush=True)


def hot_card():
    from datetime import UTC, datetime, timedelta
    from math import ceil

    start = datetime(2026, 12, 2, tzinfo=UTC)
    durations = []
    for i in range(110):
        key = f"hot-{i}"
        data = payload(key)
        data.update(card_uid="one-hot-card", tx_timestamp=(start + timedelta(seconds=i)).isoformat())
        tick = time.perf_counter_ns()
        request("POST", "scoring", 200, data, {"Idempotency-Key": key})
        if i >= 10:
            durations.append((time.perf_counter_ns() - tick) / 1e6)
    durations.sort()
    print(
        "hot-card c=1 warmup=10 n=100 loopback HTTP ms",
        *(f"p{p}={durations[ceil(len(durations) * p / 100) - 1]:.3f}" for p in (50, 95, 99)),
    )


def exploration_smoke(*, disabled=False):
    """Use locked Champion weights, real velocity and a private throwaway salt."""
    import hashlib
    import hmac

    salt = os.environ["FRAUD_EXPLORATION_SALT"].encode("utf-8")
    assert float(os.environ["FRAUD_EXPLORATION_RATE"]) == (0 if disabled else 0.03)

    def send(data):
        body, _ = request("POST", "scoring", 200, data, {"Idempotency-Key": data["external_tx_id"]})
        return body

    def selected(prefix):
        for i in range(10000):
            key = f"{prefix}-{i}"
            digest = hmac.new(salt, key.encode("utf-8"), hashlib.sha256).digest()
            if int.from_bytes(digest[:8], "big") / (1 << 64) < 0.03:
                return key
        raise RuntimeError("No fixture in the exploration bucket")

    seed = payload("velocity-seed")
    seed.update(device_id="fixture-device", card_uid="card_1500_addr_missing")
    seed["features"].update(ProductCD="C", card1=1500, addr1=None, P_emaildomain="gmail.com")
    if disabled:
        seed.update(external_tx_id="off-seed", device_id="off-device", card_uid="card_1500_off")
    send(seed)
    chosen = {
        **seed,
        "external_tx_id": selected("disabled" if disabled else "bounded"),
        "tx_timestamp": "2026-12-01T11:00:01Z",
        "amount": 150,
        "features": {**seed["features"], "TransactionAmt": 150},
    }
    a = send(chosen)
    if disabled:
        assert a["decision"] == "BLOCK" and send(chosen) == a
        print("Kill-switch selected candidate remains BLOCK, retry identical")
        return
    assert a["decision"] == "REVIEW" and send(chosen) == a
    rule = {
        "rule_id": "HARD_BLOCK",
        "priority": 0,
        "enabled": True,
        "action": "BLOCK",
        "all": [{"field": "amount", "op": "gte", "value": 150}],
    }
    request("PUT", "rules/HARD_BLOCK", 200, rule, {"X-Admin-Token": os.environ["FRAUD_ADMIN_TOKEN"]})
    assert send({**chosen, "external_tx_id": selected("deny")})["decision"] == "BLOCK"
    rule["enabled"] = False
    request("PUT", "rules/HARD_BLOCK", 200, rule, {"X-Admin-Token": os.environ["FRAUD_ADMIN_TOKEN"]})
    print("HTTP exploration review, identical JSON retry, hard block, private fields=0")


def paired_metrics():
    from prometheus_client.parser import text_string_to_metric_families

    conn = HTTPConnection("127.0.0.1", 8000, timeout=10)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        assert response.status == 200
        names = (
            "fraud_exploration_eligible_total",
            "fraud_exploration_routed_total",
            "fraud_exploration_propensity_min",
            "fraud_shadow_disagreement_total",
            "fraud_shadow_score_abs_diff_count",
            "fraud_shadow_score_abs_diff_sum",
            "fraud_shadow_decision_agreement_ratio",
        )
        values = {
            s.name: s.value
            for family in text_string_to_metric_families(response.read().decode("utf-8"))
            for s in family.samples
            if s.name in names
        }
    finally:
        conn.close()
    assert values[names[0]] >= 1 and values[names[1]] >= 1 and values[names[2]] == 0.03
    assert values[names[4]] == 4 and values[names[5]] > 0 and values[names[6]] == 1 - values[names[3]] / 4
    print(json.dumps(values))


def verify_replay(sql, probe):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ml.src.chronon_consistency import SNAPSHOT_QUERY, compare_snapshots

    print(probe("exploration_smoke()"), flush=True)
    audit = sql("""SELECT split_part(t.external_tx_id,'-',1),f.raw_decision,f.decision,
        f.is_explored,f.logged_propensity,c.case_source,f.exploration_policy_version IS NOT NULL
        FROM transactions t JOIN fraud_predictions f ON f.transaction_id=t.id
        JOIN review_cases c ON c.transaction_id=t.id
        WHERE t.external_tx_id LIKE 'bounded-%' OR t.external_tx_id LIKE 'deny-%'
        ORDER BY t.external_tx_id""")
    print(audit, flush=True)
    assert audit.splitlines() == ["bounded|BLOCK|REVIEW|t|0.03|exploration|t", "deny|BLOCK|BLOCK|f|1|policy|f"]
    for _ in range(25):
        if sql("SELECT count(*) FROM shadow_predictions") == "4":
            break
        time.sleep(0.2)
    print(probe("paired_metrics()"), flush=True)
    records = [json.loads(line) for line in sql(SNAPSHOT_QUERY).splitlines()]
    assert len(records) == 4
    size = max(len(json.dumps(row["_chronon_snapshot"]).encode("utf-8")) for row in records)
    result = compare_snapshots(records)
    print(
        result["status"],
        "rows",
        result["rows"],
        "columns",
        len(result["columns"]),
        "max_abs_diff",
        result["max_abs_diff"],
        "max snapshot bytes",
        size,
        flush=True,
    )
    assert size < 1024 and result["status"] == "CHRONON_PARITY_PASS"


def transitions():
    result = authorized("POST", "models/eligible-copy/promote")
    assert result["champion"]["model_version"] == "eligible-copy"
    rollback = result["challenger"]["model_version"]
    assert authorized("POST", f"models/{rollback}/rollback")["champion"]["model_version"] == rollback


async def kafka():
    from aiokafka import AIOKafkaConsumer  # type: ignore[import-untyped]

    async with AIOKafkaConsumer(
        "transactions.scored",
        bootstrap_servers=os.environ["FRAUD_KAFKA_BOOTSTRAP"],
        group_id=None,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
    ) as consumer:
        record = await asyncio.wait_for(consumer.getone(), timeout=30)
        assert record.key == b"e2e"
        data = json.loads(record.value)
        assert not any(key.startswith("_") for key in data)
        assert data["event_id"] == data["transaction_id"]
        print(dict(record.headers)["traceparent"].decode("ascii"))


def overload():
    # The HTTP Expect handshake holds 33 admitted uploads per worker at the body boundary.
    # Then the 100th client measures a complete rejection on a preconnected socket.
    import socket

    held = []
    rejects = []
    extra = 0

    def head(index):
        key = f"saturation-{index}"
        data = json.dumps(payload(key)).encode("utf-8")
        header = (
            f"POST /v1/scoring HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            f"Idempotency-Key: {key}\r\nContent-Length: {len(data)}\r\nConnection: close\r\n"
        )
        return header.encode("ascii"), data

    def headers(sock):
        reply = b""
        while b"\r\n\r\n" not in reply:
            block = sock.recv(4096)
            if not block:
                raise RuntimeError("Missing HTTP response")
            reply += block
        return reply.lower()

    def rejected(reply):
        return reply.startswith(b"http/1.1 503 ") and b"\r\nretry-after: 1\r\n" in reply

    address = ("127.0.0.1", 8000)
    try:
        for i in range(500):
            sock = socket.create_connection(address, timeout=10)
            header, data = head(i)
            sock.sendall(header + b"Expect: 100-continue\r\n\r\n")
            reply = headers(sock)
            if reply.startswith(b"http/1.1 100 "):
                held.append((sock, data))
                if len(held) == 99:
                    break
            else:
                sock.close()
                assert rejected(reply)
                extra += 1
        assert len(held) == 99
        for i in range(100):
            header, data = head(500 + i)
            with socket.create_connection(address, timeout=10) as sock:
                start = time.perf_counter_ns()
                sock.sendall(header + b"\r\n" + data)
                reply = headers(sock)
                rejects.append((time.perf_counter_ns() - start) / 1e6)
                assert rejected(reply)
        for sock, data in held:
            sock.sendall(data)
            assert headers(sock).startswith(b"http/1.1 200 ")
    finally:
        for sock, _ in held:
            sock.close()

    conn = HTTPConnection("127.0.0.1", 8000, timeout=5)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        assert response.status == 200
        body = response.read().decode("utf-8")
    finally:
        conn.close()
    count = next(
        float(line.split()[1]) for line in body.splitlines() if line.startswith("fraud_admission_rejected_total ")
    )
    assert count == len(rejects) + extra
    rejects.sort()
    print(
        f"c=100, 200=99, setup 503={extra}, measured 503=100, 500=0, Retry-After=1, rejected_total={count}, "
        f"headers ms p50={rejects[49]:.3f} p95={rejects[94]:.3f} max={max(rejects):.3f}",
        flush=True,
    )
    assert max(rejects) < 5


def main():
    project = "fraud-platform-" + uuid.uuid4().hex[:12]
    password = secrets.token_hex(24)
    token = secrets.token_hex(24)
    env = {
        **os.environ,
        "FRAUD_POSTGRES_PASSWORD": password,
        "FRAUD_ADMIN_TOKEN": token,
        "FRAUD_EXPLORATION_SALT": secrets.token_hex(32),
        "COMPOSE_PROJECT_NAME": project,
        "COMPOSE_DISABLE_ENV_FILE": "1",
        "FRAUD_DATABASE_URL": f"postgresql+asyncpg://fraud:{password}@postgres:5432/fraud",
        "FRAUD_BACKEND_IMAGE": "fintech-fraud-shield/backend:local",
        "FRAUD_WORKER_IMAGE": "fintech-fraud-shield/worker:local",
        "FRAUD_UVICORN_WORKERS": "3",
        "FRAUD_EXPLORATION_RATE": "0.03",
    }

    def docker(*cmd, document=None):
        p = subprocess.run(
            ["docker", *cmd], encoding="utf-8", input=document, capture_output=True, env=env, check=False, timeout=180
        )
        if p.returncode:
            detail = (
                (p.stdout[-400:] + " " + p.stderr[-1000:])
                .replace(password, "***")
                .replace(token, "***")
                .replace(env["FRAUD_EXPLORATION_SALT"], "***")
            )
            raise RuntimeError(f"{cmd[0]} {p.returncode} " + detail)
        return p.stdout.strip()

    def compose(*cmd, document=None):
        return docker("compose", "-f", "infra/docker-compose.release.yml", *cmd, document=document)

    def up(*services):
        compose("up", "--no-build", "--pull", "never", "--wait", "--wait-timeout", "90", "-d", *services)

    def sql(statement):
        return compose(
            "exec",
            "-T",
            "postgres",
            "psql",
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            "fraud",
            "-d",
            "fraud",
            "-Atc",
            statement,
        )

    def probe(expression, service="backend"):
        source = Path(__file__).read_text(encoding="utf-8")
        doc = "__name__='probe'\n" + source + "\n" + expression
        return compose("exec", "-T", service, "python", "-", document=doc)

    try:
        up("postgres", "redis", "redpanda")
        migration_roundtrip(compose, sql)
        up("backend", "outbox-relay", "stream-consumer")
        assert sql("SHOW synchronous_commit") == "on"
        logs = compose("logs", "--no-log-prefix", "backend")
        assert logs.count("postgres synchronous_commit=on") >= 3
        print("postgres synchronous_commit=on on all three workers", flush=True)
        result = probe("smoke()")
        print(result, flush=True)
        trace = result.split()[-1]
        assert trace == sql("SELECT traceparent FROM scoring_outbox")
        assert trace == probe("asyncio.run(kafka())", "stream-consumer")
        for _ in range(30):
            lines = compose("logs", "--no-log-prefix", "stream-consumer").splitlines()
            if any(
                line.startswith("{") and trace in line and json.loads(line)["trace_id"] == trace[3:35] for line in lines
            ):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("Missing committed consumer trace")
        print("HTTP = TX1 = Kafka = consumer", trace, flush=True)

        verify_replay(sql, probe)
        legacy = sql("""SELECT jsonb_build_array(o.payload,jsonb_build_object(
              'transaction_id',t.id,'decision',f.decision,'latency_ms',f.latency_ms,
              'calibrated_prob',f.calibrated_prob,'model_version',f.model_version,'schema_hash',m.schema_hash))
              FROM scoring_outbox o JOIN transactions t ON t.id=o.transaction_id
              JOIN fraud_predictions f ON f.transaction_id=t.id JOIN model_versions m USING(model_version)""")
        assert len(legacy.splitlines()) == 4
        for row in legacy.splitlines():
            check_legacy_filters(*json.loads(row))
        print("legacy v2.2.1 filters replay/publish 4/4", flush=True)
        print(probe("hot_card()"), flush=True)
        assert (
            sql("""SELECT count(*),count(*) FILTER (WHERE (o.payload->'_policy'->>'degraded_mode')::boolean)
                     FROM transactions t JOIN scoring_outbox o ON t.id=o.transaction_id
                     WHERE t.card_uid='one-hot-card'""")
            == "110|0"
        )
        print("hot-card 110/110, degraded=0", flush=True)
        env.update(FRAUD_EXPLORATION_RATE="0.0")
        up("backend")
        print(probe("exploration_smoke(disabled=True)"), flush=True)
        switched = sql("""SELECT f.raw_decision,f.decision,f.is_explored,f.logged_propensity,
            o.payload->'_policy'->>'rule_id' IS NULL,f.exploration_policy_version IS NULL
            FROM transactions t JOIN fraud_predictions f ON f.transaction_id=t.id
            JOIN scoring_outbox o ON t.id=o.transaction_id WHERE t.external_tx_id LIKE 'disabled-%'""")
        print("FRAUD_EXPLORATION_RATE=0.0", switched, flush=True)
        assert switched == "BLOCK|BLOCK|f|1|t|t"
        env.update(FRAUD_EXPLORATION_RATE="0.03")

        # Saturate all three workers independently of the benchmark defaults.
        env.update(FRAUD_ADMISSION_MIN="33", FRAUD_ADMISSION_INITIAL="33", FRAUD_ADMISSION_MAX="33")
        up("backend")
        print(probe("overload()"), flush=True)

        # Only on this disposable DB, after all scoring. Never promote the held shadow.
        sql("""BEGIN;
            UPDATE model_versions SET state='RETIRED' WHERE state='CHALLENGER';
            INSERT INTO model_versions(model_version,state,artifact_uri,schema_hash,threshold_review,threshold_block)
            SELECT 'eligible-copy','CHALLENGER',artifact_uri,schema_hash,threshold_review,threshold_block
            FROM model_versions WHERE state='CHAMPION';
            COMMIT;""")
        print("Eligible copy of active weights", probe("transitions()"), flush=True)
        assert sql("SELECT deadlocks FROM pg_stat_database WHERE datname=current_database()") == "0"
    finally:
        compose("down", "--volumes", "--remove-orphans")
        label = "label=com.docker.compose.project=" + project
        remaining = [
            len(docker(*cmd, "--filter", label, "-q").split())
            for cmd in (("ps", "-a"), ("volume", "ls"), ("network", "ls"))
        ]
        print("Docker leftovers", remaining, flush=True)
        assert not any(remaining)


if __name__ == "__main__":
    main()
