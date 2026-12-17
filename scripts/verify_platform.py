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


def transitions():
    result = authorized("POST", "models/eligible-copy/promote")
    assert result["champion"]["model_version"] == "eligible-copy"
    rollback = result["challenger"]["model_version"]
    assert authorized("POST", f"models/{rollback}/rollback")["champion"]["model_version"] == rollback


async def kafka():
    from aiokafka import AIOKafkaConsumer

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
        "COMPOSE_PROJECT_NAME": project,
        "COMPOSE_DISABLE_ENV_FILE": "1",
        "FRAUD_DATABASE_URL": f"postgresql+asyncpg://fraud:{password}@postgres:5432/fraud",
        "FRAUD_BACKEND_IMAGE": "fintech-fraud-shield/backend:local",
        "FRAUD_WORKER_IMAGE": "fintech-fraud-shield/worker:local",
        "FRAUD_UVICORN_WORKERS": "3",
    }

    def docker(*cmd, document=None):
        p = subprocess.run(
            ["docker", *cmd], encoding="utf-8", input=document, capture_output=True, env=env, check=False, timeout=180
        )
        if p.returncode:
            detail = (p.stdout[-400:] + " " + p.stderr[-1000:]).replace(password, "***").replace(token, "***")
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
        compose("run", "--rm", "--no-deps", "backend", "alembic", "-c", "backend/alembic.ini", "upgrade", "head")
        up("backend", "outbox-relay", "stream-consumer")
        result = probe("smoke()")
        print(result, flush=True)
        trace = result.split()[-1]
        assert trace == sql("SELECT payload->>'_traceparent' FROM scoring_outbox")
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
