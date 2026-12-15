"""Controlled ASGI or release HTTP benchmark on a disposable stack. Exit 1 on any p95 miss."""

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--threshold-ms", type=float, default=40)
    parser.add_argument("--mode", choices=["asgi", "container"], default="asgi")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args(argv)
    if args.samples < 100 or args.runs < 2 or args.warmup < 1:
        parser.error("Require samples >= 100, runs >= 2 and warmup >= 1")
    if not math.isfinite(args.threshold_ms) or not 0 < args.threshold_ms <= 40:
        parser.error("Threshold must be positive and at most 40 ms")
    return args


def verdict(p95s, threshold):
    return 0 if p95s and all(p < threshold for p in p95s) else 1


def report(args, rows):
    samples = []
    for run in range(args.runs):
        for action in ("APPROVE", "REVIEW", "BLOCK"):
            batch = [r for r in rows if r["run"] == run and r["action"] == action]
            if len(batch) != args.samples:
                raise ValueError("Incomplete benchmark run")
            p95 = float(np.percentile([r["total_ms"] for r in batch], 95))
            samples.append(p95)
            print(f"run={run + 1} {action} n={args.samples} p95={p95:.3f} ms", flush=True)
    if args.profile:
        for action in ("APPROVE", "REVIEW", "BLOCK"):
            batch = [r for r in rows if r["action"] == action]
            keys = [k for k in batch[0] if k not in ("action", "run")]
            stats = {k: np.percentile([r[k] for r in batch], [50, 95]).round(4).tolist() for k in keys}
            print("PROFILE", action, json.dumps(stats), flush=True)
    return verdict(samples, args.threshold_ms)


async def workload(args, request):
    rows = []
    for key, action, minimum in (("FORCE_REVIEW", "REVIEW", 200), ("HARD_BLOCK", "BLOCK", 300)):
        rule = {
            "rule_id": key,
            "priority": 1 if action == "BLOCK" else 2,
            "action": action,
            "enabled": True,
            "all": [{"field": "amount", "op": "gte", "value": minimum}],
        }
        reply, _ = await request("PUT", "/v1/rules/" + key, rule, {})
        if reply != rule:
            raise ValueError("Rule setup failed")
    cases = [("APPROVE", 120), ("REVIEW", 200), ("BLOCK", 300)]
    for run in range(args.runs):
        for action, amount in cases:
            for i in range(args.warmup + args.samples):
                key = f"perf-{run}-{action}-{i}"
                start = perf_counter_ns()
                payload = {
                    "external_tx_id": key,
                    "amount": amount,
                    "card_uid": "card_" + key,
                    "tx_timestamp": "2026-12-01T11:00:00Z",
                    "features": {
                        "TransactionAmt": amount,
                        "ProductCD": "W",
                        "card1": 2001,
                        "addr1": 110,
                        "P_emaildomain": "gmail.com",
                    },
                }
                async with asyncio.timeout(180):
                    result, headers = await request("POST", "/v1/scoring", payload, {"Idempotency-Key": "key-" + key})
                elapsed = (perf_counter_ns() - start) / 1e6
                if result["decision"] != action:
                    raise ValueError("Unexpected scoring decision")
                if i >= args.warmup:
                    row = json.loads(headers["x-benchmark"]) if args.profile else {}
                    row.update(run=run, action=action, total_ms=elapsed)
                    rows.append(row)
        cases = cases[1:] + cases[:1]
    return report(args, rows)


async def measure(settings, args):
    import httpx

    from backend.app.main import create_app
    from scripts.latency_probe import profiled

    app = create_app(settings)
    transport = httpx.ASGITransport(app=profiled(app) if args.profile else app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        (await client.get("/readyz")).raise_for_status()

        async def request(method, path, body, headers):
            response = await client.request(method, path, json=body, headers=headers)
            response.raise_for_status()
            return response.json(), response.headers

        status = await workload(args, request)
        await asyncio.wait_for(app.state.shadow.queue.join(), timeout=30)
        if app.state.shadow_errors._value.get():
            raise RuntimeError("Shadow failures during benchmark")
        return status


def network_client(args):
    from http.client import HTTPConnection

    conn = HTTPConnection("backend", 8000, timeout=15)

    async def request(method, path, body, headers):
        conn.request(method, path, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json", **headers})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        return json.loads(data), response.headers

    try:
        return asyncio.run(workload(args, request))
    finally:
        conn.close()


def container(args):
    import os
    import secrets
    import subprocess
    import time
    import uuid

    project = "fraud-latency-" + uuid.uuid4().hex[:12]
    password = secrets.token_urlsafe(24)
    tag = "fintech-fraud-shield/backend:local"
    env = {
        **os.environ,
        "COMPOSE_PROJECT_NAME": project,
        "COMPOSE_DISABLE_ENV_FILE": "1",
        "FRAUD_POSTGRES_PASSWORD": password,
        "FRAUD_BACKEND_IMAGE": tag,
        "FRAUD_DATABASE_URL": f"postgresql+asyncpg://fraud:{password}@postgres:5432/fraud",
        "FRAUD_ADMIN_TOKEN": secrets.token_hex(24),
    }

    def docker(*cmd, document=None, allowed=(0,)):
        p = subprocess.run(
            ["docker", *cmd], env=env, encoding="utf-8", input=document, capture_output=True, timeout=180, check=False
        )
        if p.returncode not in allowed:
            error = p.stderr[-800:].replace(password, "***").replace(env["FRAUD_ADMIN_TOKEN"], "***")
            raise RuntimeError(f"Docker {cmd[0]} exit={p.returncode} {error}")
        return p

    files = ["-f", "infra/docker-compose.release.yml"]
    config = None
    if args.profile:
        probe = Path(__file__).with_name("latency_probe.py").read_text(encoding="utf-8")
        config = json.dumps({"services": {"backend": {"command": ["python", "-c", probe]}}})
        files.extend(["-f", "-"])

    def compose(*cmd):
        return docker("compose", *files, *cmd, document=config).stdout.strip()

    def up(*services):
        compose("up", "--no-build", "--pull", "never", "--wait", "--wait-timeout", "90", "-d", *services)

    def query(sql):
        return compose(
            "exec", "-T", "postgres", "psql", "-X", "-v", "ON_ERROR_STOP=1", "-U", "fraud", "-d", "fraud", "-Atc", sql
        )

    try:
        up("postgres", "redis")
        if query("SHOW synchronous_commit") != "on":
            raise RuntimeError("Unexpected PostgreSQL durability")
        compose("run", "--rm", "--no-deps", "backend", "alembic", "-c", "backend/alembic.ini", "upgrade", "head")
        up("backend")
        # Stream the same benchmark into the client container without a bind mount.
        source = "__name__ = 'latency_client'\n" + Path(__file__).read_text(encoding="utf-8")
        source += "\nsys.exit(network_client(argparse.Namespace(**" + repr(vars(args)) + ")))"
        result = docker(
            "run",
            "--rm",
            "--label",
            "fraud.benchmark=" + project,
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--network",
            project + "_default",
            "-i",
            tag,
            "python",
            "-",
            document=source,
            allowed=(0, 1),
        )
        print(result.stdout, flush=True)
        if result.stdout.count("p95=") != args.runs * 3:
            raise RuntimeError("Incomplete HTTP benchmark: " + result.stderr[-600:])
        n = (args.samples + args.warmup) * 3 * args.runs
        for _ in range(20):
            counts = query(
                "SELECT count(*),count(*) FILTER (WHERE projected),(SELECT count(*) FROM shadow_predictions) FROM scoring_outbox"
            )
            if counts == f"{n}|{n}|{n}":
                break
            time.sleep(0.25)
        else:
            raise RuntimeError(f"Unexpected outbox/projected/shadow counts: {counts}")
        print("outbox/projected/shadow", counts, flush=True)
        return result.returncode
    finally:
        # A timed-out Docker CLI can leave its client running. Only clean this project.
        for uid in docker("ps", "-aq", "--filter", "label=fraud.benchmark=" + project).stdout.split():
            docker("rm", "-f", uid, allowed=(0, 1))
        compose("down", "--volumes", "--remove-orphans")
        label = "label=com.docker.compose.project=" + project
        leftovers = [
            len(docker(*cmd, "--filter", label, "-q").stdout.split())
            for cmd in (("ps", "-a"), ("volume", "ls"), ("network", "ls"))
        ]
        print("Docker leftovers", leftovers, flush=True)
        if any(leftovers):
            raise RuntimeError("Release benchmark resources remain")


def main():
    args = options()
    if args.mode == "container":
        return container(args)
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "tests")]
    from conftest import _compose_stack
    from test_scoring_acid_and_locks import scoring_stack

    with scoring_stack(_compose_stack) as settings:
        return asyncio.run(measure(settings, args))


if __name__ == "__main__":
    sys.exit(main())
