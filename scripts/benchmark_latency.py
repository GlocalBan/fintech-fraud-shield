"""Controlled ASGI or release HTTP benchmark on a disposable stack. Exit 1 on any p95 miss."""

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np


def levels(value):
    numbers = [int(x) for x in value.split(",")]
    if len(set(numbers)) != len(numbers) or min(numbers) < 1:
        raise argparse.ArgumentTypeError("Use distinct positive concurrency levels")
    return numbers


POOL_CAP = 72


def disk_ok(errors, degraded, peak, capacity=POOL_CAP):
    return not any(errors) and not any(degraded) and 0 < peak < capacity <= 80 and peak <= POOL_CAP


def admission_stats(accepted, statuses, elapsed):
    """Report useful throughput separately from all attempts, including rejections."""
    ok = sum(accepted)
    shed = sum(not success and status == 503 for success, status in zip(accepted, statuses, strict=True))
    return {
        "accepted": ok,
        "admission_503": shed,
        "other_errors": len(accepted) - ok - shed,
        "success_rps": ok / elapsed,
    }


def full_projection(counts, n):
    return counts == f"{n}|{n}|{n}"


def batch_ratio(before, after, expected):
    rows, flushes, dropped = (end - start for start, end in zip(before, after, strict=True))
    if rows != expected or not 0 < flushes <= rows or dropped:
        raise ValueError(f"Incomplete projection evidence: {rows=} {flushes=} {dropped=} {expected=}")
    return rows / flushes


def batch_counts(conn):
    conn.request("GET", "/metrics")
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError("Unable to scrape batch metrics")
    counters = {}
    for line in response.read().decode("utf-8").splitlines():
        if line.startswith("fraud_projection_batcher_"):
            name, value = line.split()
            counters[name] = int(float(value))
    return tuple(counters[f"fraud_projection_batcher_{name}_total"] for name in ("rows", "flushes", "dropped"))


def summarize(row, elapsed):
    # Partition each request before aggregation. Hold and lag overlap the timed phases.
    row["total_http_ms"] = elapsed
    row["transport_ms"] = elapsed - row["server_ms"]
    exclusive = (
        "pool_checkout_ms",
        "tx_commit_ms",
        "claim",
        "history",
        "persist",
        "project",
        "redis_read",
        "redis_write",
        "inference_wall_ms",
        "shap_ms",
        "metrics",
        "shadow_enqueue",
    )
    row["residual_ms"] = row["server_ms"] - sum(row.get(k, 0) for k in exclusive)
    if "score_wall_ms" in row:
        row["routing_ms"] = row["server_ms"] - row["score_wall_ms"] - row.get("metrics", 0)
        row["redis_dispatch_ms"] = row["redis_wall_ms"] - row.get("redis_read", 0) - row.get("redis_write", 0)
        row["tx_cleanup_ms"] = row["tx_exit_ms"] - row.get("tx_commit_ms", 0)
        row["other_ms"] = row["residual_ms"] - row["routing_ms"] - row["redis_dispatch_ms"] - row["tx_cleanup_ms"]


async def disk_client(args):
    import os
    from concurrent.futures import ThreadPoolExecutor
    from http.client import HTTPConnection, HTTPException

    import asyncpg  # type: ignore[import-untyped]

    db = await asyncpg.connect(os.environ["FRAUD_DATABASE_URL"].replace("postgresql+asyncpg:", "postgresql:"))
    maximum = int(await db.fetchval("SHOW max_connections"))
    loop = asyncio.get_running_loop()
    failed = False
    shed = 0

    def worker(conn, level, phase, ids):
        results = []
        for i in ids:
            key = f"disk-{level}-{phase}-{i}"
            amount = (120, 250, 1500)[i % 3]
            body = {
                "external_tx_id": key,
                "card_uid": "card_" + key,
                "amount": amount,
                "tx_timestamp": "2026-12-01T11:00:00Z",
                "features": {
                    "TransactionAmt": amount,
                    "ProductCD": "W",
                    "card1": 2001,
                    "addr1": 110,
                    "P_emaildomain": "gmail.com",
                },
            }
            start = perf_counter_ns()
            ok = degraded = False
            status = 0
            phases = {}
            try:
                conn.request(
                    "POST",
                    "/v1/scoring",
                    json.dumps(body).encode("utf-8"),
                    {"Content-Type": "application/json", "Idempotency-Key": key},
                )
                response = conn.getresponse()
                result = json.loads(response.read())
                status = response.status if response.status != 503 or response.getheader("Retry-After") == "1" else 0
                ok = response.status == 200 and bool(result.get("transaction_id"))
                header = response.getheader("X-Fraud-Degraded-Mode")
                ok = ok and header in ("true", "false")
                degraded = header == "true"
                if args.profile and ok:
                    phases = json.loads(response.getheader("x-benchmark"))
            except (HTTPException, OSError, ValueError):
                conn.close()
            results.append(((perf_counter_ns() - start) / 1e6, not ok, degraded, phases, status))
        return results

    try:
        for level in args.concurrency:
            connections = [HTTPConnection("backend", 8000, timeout=15) for _ in range(level)]
            try:
                # Observe real readiness, never clear failure counters between levels.
                probe = connections[0]
                probe.request("GET", "/readyz")
                response = probe.getresponse()
                if response.status != 200 or json.loads(response.read()) != {"status": "ok"}:
                    raise RuntimeError("Breaker is not CLOSED")
                print("CLOSED", level, "max_connections", maximum, flush=True)
                with ThreadPoolExecutor(max_workers=level) as pool:
                    for phase, n in (("warm", args.warmup), ("load", args.requests_per_level)):
                        before = batch_counts(probe)
                        peak = waiting = 0
                        start = perf_counter_ns()
                        tasks = asyncio.gather(
                            *(
                                loop.run_in_executor(pool, worker, c, level, phase, range(i, n, level))
                                for i, c in enumerate(connections)
                            )
                        )
                        while not tasks.done():
                            value = await db.fetchval("""SELECT count(*) FROM pg_stat_activity
                               WHERE datname=current_database() AND backend_type='client backend' AND pid<>pg_backend_pid()""")
                            peak = max(peak, value)
                            if args.profile:
                                waiters = await db.fetchval("""SELECT count(*) FROM pg_locks
                                    WHERE locktype='advisory' AND NOT granted AND classid=4063""")
                                waiting = max(waiting, waiters)
                            await asyncio.wait([tasks], timeout=0.005)
                        elapsed = (perf_counter_ns() - start) / 1e9
                        records = [item for batch in await tasks for item in batch]
                        times, errors, degraded, profiles, statuses = zip(*records, strict=True)
                        if len(records) != n:
                            raise ValueError("Incomplete disk workload")
                        failed |= not disk_ok(errors, degraded, peak, args.pool_cap)
                        counts = admission_stats([not error for error in errors], statuses, elapsed)
                        shed += counts["admission_503"]
                        good = [ms for ms, error in zip(times, errors, strict=True) if not error]
                        success_p95 = f"{np.percentile(good, 95):.3f}" if good else "none"
                        print(
                            f"admission level={level} phase={phase} accepted={len(good)} "
                            f"503={counts['admission_503']} other_errors={counts['other_errors']} "
                            f"success_rps={counts['success_rps']:.3f} success_p95_ms={success_p95}",
                            flush=True,
                        )
                        # Scrape outside both timed regions. Do not count the warm-up tail in load.
                        for _ in range(50):
                            after = batch_counts(probe)
                            if after[0] - before[0] >= len(good) or counts["other_errors"] or any(degraded):
                                break
                            await asyncio.sleep(0.02)
                        if phase == "load":
                            if not any(errors) and not any(degraded):
                                ratio = batch_ratio(before, after, n)
                                print("UNNEST", level, n, after[1] - before[1], round(ratio, 4), flush=True)
                            if args.profile:
                                for row, elapsed_ms in zip(profiles, times, strict=True):
                                    if row:
                                        summarize(row, elapsed_ms)
                                        if row["write_scopes"] != 1 or row["tx2_ms"] != 0:
                                            raise RuntimeError("Unexpected scoring write transaction")
                                # Admission rejections have no scoring phases. Exclude them from timings.
                                profiles = tuple(row for row in profiles if row)
                                if len(profiles) != len(good):
                                    raise RuntimeError("Missing successful scoring profile")
                                keys = sorted(set().union(*profiles))
                                stats = {
                                    k: np.percentile([r.get(k, 0) for r in profiles], [50, 95]).round(4).tolist()
                                    for k in keys
                                }
                                print(
                                    "MEANS",
                                    level,
                                    json.dumps(
                                        {k: round(float(np.mean([r.get(k, 0) for r in profiles])), 4) for k in keys}
                                    ),
                                    flush=True,
                                )
                                print("PROFILE", level, "email_waiters_peak", waiting, json.dumps(stats), flush=True)
                            p50, p95, p99 = np.percentile(times, [50, 95, 99])
                            print(
                                f"level={level} n={n} rps={n / elapsed:.3f} p50={p50:.3f} p95={p95:.3f} p99={p99:.3f} "
                                f"errors={sum(errors) * 100 / n:.3f}% degraded={sum(degraded)} db_peak={peak}/{args.pool_cap} "
                                f"pool_limit_reached={peak >= args.pool_cap}",
                                flush=True,
                            )
                        else:
                            print("warmup", level, "errors", sum(errors), "degraded", sum(degraded), flush=True)
            finally:
                for c in connections:
                    c.close()
    finally:
        await db.close()
    print("admission_rejections", shed, flush=True)
    return int(failed)


DISK_CONFIG = """services:
  postgres:
    tmpfs: !reset []
    volumes: !override
      - pg_disk:/var/lib/postgresql/data
      - pg_run:/var/run/postgresql
      - pg_tmp:/tmp
volumes:
  pg_disk: {}
  pg_run: {}
  pg_tmp: {}
"""


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--concurrency", type=levels, default=[1, 10, 25, 50])
    parser.add_argument("--requests-per-level", type=int, default=150)
    parser.add_argument("--threshold-ms", type=float, default=40)
    parser.add_argument("--mode", choices=["asgi", "container", "container-disk-load"], default="asgi")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--outage-drill", action="store_true")
    args = parser.parse_args(argv)
    if args.outage_drill and args.mode != "container":
        parser.error("The outage drill needs a dedicated sequential container stack")
    disk = args.mode == "container-disk-load"
    if args.warmup is None:
        args.warmup = 20 if disk else 10
    if args.requests_per_level < max(args.concurrency):
        parser.error("Use enough requests for each level")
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


async def workload(args, request, *, admin_token: str | None = None):
    rows = []
    rule_headers = {"X-Admin-Token": admin_token} if admin_token is not None else {}
    for key, action, minimum in (("FORCE_REVIEW", "REVIEW", 200), ("HARD_BLOCK", "BLOCK", 300)):
        rule = {
            "rule_id": key,
            "priority": 1 if action == "BLOCK" else 2,
            "action": action,
            "enabled": True,
            "all": [{"field": "amount", "op": "gte", "value": minimum}],
        }
        reply, _ = await request("PUT", "/v1/rules/" + key, rule, rule_headers)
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
                if headers["X-Fraud-Degraded-Mode"] != "false":
                    raise ValueError("Unexpected sequential velocity degradation")
                if result["decision"] != action:
                    raise ValueError("Unexpected scoring decision")
                if i >= args.warmup:
                    row = json.loads(headers["x-benchmark"]) if args.profile else {}
                    row.update(run=run, action=action, total_ms=elapsed)
                    rows.append(row)
        cases = cases[1:] + cases[:1]
    return report(args, rows)


async def measure(settings, args):
    import secrets

    import httpx
    from pydantic import SecretStr

    from backend.app.core.config import Settings
    from backend.app.main import create_app
    from scripts.latency_probe import profiled

    app = create_app(
        settings.model_copy(
            update={
                "model_artifacts_dir": Settings().model_artifacts_dir,
                "exploration_rate": 0.03,
                "exploration_salt": SecretStr(secrets.token_hex(32)),
            }
        )
    )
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

        print(
            "ASGI roles",
            app.state.registry.meta["champion_family"],
            app.state.registry.meta["challenger_family"],
            flush=True,
        )
        token = settings.admin_token
        status = await workload(args, request, admin_token=token.get_secret_value() if token is not None else None)
        await asyncio.wait_for(app.state.shadow.queue.join(), timeout=30)
        if app.state.shadow_errors._value.get():
            raise RuntimeError("Shadow failures during benchmark")
        return status


def network_client(args):
    import os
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
        return asyncio.run(workload(args, request, admin_token=os.environ["FRAUD_ADMIN_TOKEN"]))
    finally:
        conn.close()


def scrape(compose, expected, rejected=0):
    probe = """
import pathlib,os,urllib.request
from prometheus_client.parser import text_string_to_metric_families
with urllib.request.urlopen('http://127.0.0.1:8000/metrics',timeout=10) as response:
    assert response.status==200 and response.headers['Content-Type']=='text/plain; version=0.0.4; charset=utf-8'
    body=response.read().decode('utf-8')
samples=[s for m in text_string_to_metric_families(body) for s in m.samples]
def total(name):
    return sum(s.value for s in samples if s.name==name)
pids=list(pathlib.Path(os.environ['PROMETHEUS_MULTIPROC_DIR']).glob('counter_*.db'))
print('metrics HTTP 200, workers',len(pids),'scores',total('fraud_scoring_requests_total'),
      'timings',total('fraud_scoring_duration_seconds_count'),'widths',total('fraud_venn_abers_interval_width_count'))
assert total('fraud_scoring_requests_total')==total('fraud_scoring_duration_seconds_count')==expected
assert total('fraud_venn_abers_interval_width_count')==expected and total('fraud_scoring_duration_seconds_sum')>0
assert len(pids)==int(os.environ['FRAUD_UVICORN_WORKERS'])
assert total('fraud_admission_rejected_total')==rejected
"""
    print(
        compose("exec", "-T", "backend", "python", "-c", f"expected={expected}\nrejected={rejected}\n" + probe),
        flush=True,
    )


def outage(compose, up):
    probe = """
import json,time,urllib.request
from urllib.error import HTTPError
def score(i):
    key=('offline-' if offline else 'recovery-')+str(i)
    data={"external_tx_id":key,"card_uid":key,"amount":250,"features":{"TransactionAmt":250,"ProductCD":"W","card1":11},
          "tx_timestamp":"2026-12-01T11:01:00Z"}
    req=urllib.request.Request("http://127.0.0.1:8000/v1/scoring",json.dumps(data).encode('utf-8'),
                               {"Content-Type":"application/json","Idempotency-Key":key})
    with urllib.request.urlopen(req,timeout=10) as r:
        assert r.status==200
        return r.headers['X-Fraud-Degraded-Mode'],json.loads(r.read().decode('utf-8'))['decision']
if offline:
    rows=[score(i) for i in range(4)]
    assert rows==[('true','REVIEW')]*4
    print('Redis stopped, 4x250 USD, 4x200 REVIEW degraded, 0 HTTP 500')
else:
    for i in range(30):
        if score(i)[0]=='false':
            print('Redis recovery HTTP 200, degraded=false')
            break
        time.sleep(.3)
    else:
        raise RuntimeError('Recovery not observed')
"""
    compose("stop", "redis")
    try:
        print(compose("exec", "-T", "backend", "python", "-c", "offline=True\n" + probe), flush=True)
    finally:
        up("redis")
    print(compose("exec", "-T", "backend", "python", "-c", "offline=False\n" + probe), flush=True)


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
        "FRAUD_EXPLORATION_SALT": secrets.token_hex(32),
    }

    def docker(*cmd, document=None, allowed=(0,)):
        p = subprocess.run(
            ["docker", *cmd], env=env, encoding="utf-8", input=document, capture_output=True, timeout=180, check=False
        )
        if p.returncode not in allowed:
            error = (
                p.stderr[-800:]
                .replace(password, "***")
                .replace(env["FRAUD_ADMIN_TOKEN"], "***")
                .replace(env["FRAUD_EXPLORATION_SALT"], "***")
            )
            raise RuntimeError(f"Docker {cmd[0]} exit={p.returncode} {error}")
        return p

    files = ["-f", "infra/docker-compose.release.yml"]
    disk = args.mode == "container-disk-load"
    config = None
    if disk or args.profile:
        config = DISK_CONFIG if disk else "services:\n"
        files.extend(["-f", "-"])
    if args.profile:
        import base64

        probe = Path(__file__).with_name("latency_probe.py").read_text(encoding="utf-8")
        encoded = base64.b64encode(probe.encode("utf-8")).decode("ascii")
        loader = (
            "import os,base64,pathlib; "
            f"pathlib.Path('/tmp/latency_probe.py').write_text(base64.b64decode('{encoded}').decode('utf-8'),encoding='utf-8'); "
            "os.execlp('python','python','-m','uvicorn','latency_probe:create','--factory','--app-dir','/tmp',"
            "'--host','0.0.0.0','--port','8000','--no-access-log','--workers',os.environ['FRAUD_UVICORN_WORKERS'])"
        )
        backend = json.dumps({"command": ["python", "-c", loader]})
        assert config is not None
        config = config.replace("services:\n", "services:\n  backend: " + backend + "\n", 1)

    def compose(*cmd):
        return docker("compose", *files, *cmd, document=config).stdout.strip()

    def up(*services):
        compose("up", "--no-build", "--pull", "never", "--wait", "--wait-timeout", "90", "-d", *services)

    def query(sql):
        return compose(
            "exec", "-T", "postgres", "psql", "-X", "-v", "ON_ERROR_STOP=1", "-U", "fraud", "-d", "fraud", "-Atc", sql
        )

    if disk:
        settings = json.loads(compose("config", "--format", "json"))["services"]["backend"]["environment"]
        workers, size, overflow = (
            int(settings["FRAUD_" + key]) for key in ("UVICORN_WORKERS", "DB_POOL_SIZE", "DB_MAX_OVERFLOW")
        )
        args.pool_cap = workers * (size + overflow)
        if min(workers, size) < 1 or overflow < 0 or args.pool_cap > 80:
            raise ValueError("Unsafe backend pool settings")
        print("workers", workers, "pool", size, "overflow", overflow, "capacity", args.pool_cap, flush=True)

    try:
        up("postgres", "redis")
        if query("SHOW synchronous_commit") != "on":
            raise RuntimeError("Unexpected PostgreSQL durability")
        if disk:
            mounts = json.loads(docker("inspect", compose("ps", "-q", "postgres")).stdout)[0]["Mounts"]
            target = "/var/lib/postgresql/data"
            wal = compose("exec", "-T", "postgres", "stat", "-f", "-c", "%T", target + "/pg_wal")
            if (
                not any(
                    m["Destination"] == target and m["Type"] == "volume" and m["Name"] == project + "_pg_disk"
                    for m in mounts
                )
                or any(m["Type"] in ("tmpfs", "bind") for m in mounts)
                or wal in ("tmpfs", "ramfs")
                or query("SHOW fsync") != "on"
            ):
                raise RuntimeError("Expected disk WAL and durable commits")
            print("PGDATA=volume pg_wal=" + wal + " fsync=on synchronous_commit=on", flush=True)
        compose("run", "--rm", "--no-deps", "backend", "alembic", "-c", "backend/alembic.ini", "upgrade", "head")
        up("backend")
        # Stream the same benchmark into the client container without a bind mount.
        source = "__name__ = 'latency_client'\n" + Path(__file__).read_text(encoding="utf-8")
        client = "asyncio.run(disk_client(args))" if disk else "network_client(args)"
        source += f"\nargs=argparse.Namespace(**{vars(args)!r})\nsys.exit({client})"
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
            "--env",
            "FRAUD_DATABASE_URL" if disk else "FRAUD_ADMIN_TOKEN",
            "-i",
            tag,
            "python",
            "-",
            document=source,
            allowed=(0, 1),
        )
        print(result.stdout, flush=True)
        pair = query("""SELECT f.model_version, s.model_version, count(*)
            FROM fraud_predictions f JOIN shadow_predictions s USING(transaction_id)
            GROUP BY 1,2 ORDER BY 1,2""")
        print("primary/shadow sample", pair, flush=True)
        if result.stdout.count("p95=") != (len(args.concurrency) if disk else args.runs * 3):
            raise RuntimeError("Incomplete HTTP benchmark: " + result.stderr[-600:])
        if disk:
            n = len(args.concurrency) * (args.warmup + args.requests_per_level)
            totals = query("""SELECT count(*),count(*)-count(DISTINCT external_tx_id),
                count(*)-count(DISTINCT idempotency_key) FROM transactions""")
            print("transactions/duplicate_ids/duplicate_keys", totals, flush=True)
            # Continue diagnostics on a rejected run. The release gate still fails for any 503.
            rejected = int(
                next(line.split()[1] for line in result.stdout.splitlines() if line.startswith("admission_rejections "))
            )
            if rejected:
                if result.returncode != 1 or not 0 < rejected < n:
                    raise RuntimeError("Invalid admission accounting")
                print("FAIL Disk-WAL admission", rejected, "of", n, flush=True)
            n -= rejected
            if totals != f"{n}|0|0":
                raise RuntimeError("Disk load identity mismatch")
            for _ in range(20):
                counts = query("""SELECT count(*),count(*) FILTER (WHERE projected),
                    (SELECT count(*) FROM shadow_predictions) FROM scoring_outbox""")
                if full_projection(counts, n):
                    break
                time.sleep(0.25)
            print("outbox/projected/shadow", counts, flush=True)
            if not full_projection(counts, n):
                logs = compose("logs", "--no-log-prefix", "backend")
                for reason in ("TimeoutError", "ConnectionError", "ResponseError", "velocity_open"):
                    print("backend events", reason, logs.count(reason), flush=True)
                raise RuntimeError("Incomplete disk outbox or dropped shadow predictions")
            if (
                query(
                    """SELECT count(*) FROM scoring_outbox WHERE (payload->'_policy'->>'degraded_mode') IS DISTINCT FROM 'false'"""
                )
                != "0"
            ):
                raise RuntimeError("Persisted degraded or missing velocity audit")
            scrape(compose, n, rejected)
            return result.returncode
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
        if not args.profile:
            scrape(compose, n)
        if args.outage_drill:
            outage(compose, up)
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
    if args.mode in ("container", "container-disk-load"):
        return container(args)
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "tests")]
    from conftest import _compose_stack  # type: ignore[import-not-found]  # tests added above
    from test_scoring_acid_and_locks import scoring_stack  # type: ignore[import-not-found]

    with scoring_stack(_compose_stack) as settings:
        return asyncio.run(measure(settings, args))


if __name__ == "__main__":
    sys.exit(main())
