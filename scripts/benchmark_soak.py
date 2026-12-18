"""Disk-backed release workload coordinator. Only render-only writes into the checkout."""

import argparse
import json
import os
import secrets
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

if __package__:
    from scripts.benchmark_latency import DISK_CONFIG
else:
    from benchmark_latency import DISK_CONFIG

REPORT = Path("docs/03-performance/soak-and-chaos-v3.4.md")
RELEASE = "infra/docker-compose.release.yml"
CONFIG = DISK_CONFIG.replace(
    "\nvolumes:",
    """
  redis:
    tmpfs: !override [/tmp]
    volumes: !override [redis_disk:/data]
volumes:
  redis_disk: {}""",
)
COMMAND_TIMEOUT_SEC = 180
LIMIT = 384 * 1024**2
IMAGES = {"backend": "fintech-fraud-shield/backend:local", "worker": "fintech-fraud-shield/worker:local"}


def projection(start, end, count):
    delta = end["redis"] - start["redis"]
    wal = end["lsn"] - start["lsn"]
    if min(count, delta, wal) <= 0 or start["limit"] != LIMIT or end["limit"] != LIMIT:
        raise ValueError("Missing or invalid capacity evidence")
    forecast = start["redis"] + delta * 315000 / count
    return {
        "bytes_tx": delta / count,
        "wal_mb_tx": wal / count / 1e6,
        "forecast": forecast,
        "safe": forecast < 0.85 * LIMIT,
    }


def docker(env, *args, document=None):
    proc = subprocess.run(
        ["docker", *args],
        input=document,
        encoding="utf-8",
        capture_output=True,
        timeout=COMMAND_TIMEOUT_SEC,
        env=env,
        check=False,
    )
    if proc.returncode:
        error = proc.stderr[-1200:]
        for key in ("FRAUD_POSTGRES_PASSWORD", "FRAUD_ADMIN_TOKEN", "FRAUD_EXPLORATION_SALT"):
            if secret := env.get(key):
                error = error.replace(secret, "***")
        raise RuntimeError(f"Docker {args[0]} exited {proc.returncode}: {error}")
    return (proc.stdout + (proc.stderr if args[0] == "logs" else "")).strip()


SAMPLE = """
import asyncio,asyncpg,json,os,redis
from pathlib import Path
async def observe():
    conn=await asyncpg.connect(os.environ["FRAUD_DATABASE_URL"].replace("+asyncpg",""))
    try:
        return await conn.fetchrow('''SELECT pg_wal_lsn_diff(pg_current_wal_insert_lsn(),'0/0')::bigint AS lsn,
        count(*) AS pending FROM scoring_outbox WHERE NOT projected''')
    finally:
        await conn.close()
info=redis.Redis(host="redis",socket_timeout=4).info()
workers=[]
for p in Path('/proc').glob('[0-9]*'):
    try:
        if b'spawn_main' in (p/'cmdline').read_bytes():
            workers.append(int((p/'status').read_text(encoding='utf-8').split('VmRSS:')[1].split()[0]))
    except FileNotFoundError:
        continue
print(json.dumps(dict(asyncio.run(observe()),redis=info['used_memory'],limit=info['maxmemory'],
    aof=info['aof_current_size'],rss=sorted(workers),enabled=info['aof_enabled'])))
"""
COUNTS = """SELECT
(SELECT count(*) FROM transactions),
(SELECT count(DISTINCT idempotency_key) FROM transactions),
(SELECT count(*) FROM fraud_predictions),
count(*),count(*) FILTER (WHERE projected),
(SELECT count(*) FROM shadow_predictions),
count(*) FILTER (WHERE published),
(SELECT count(*) FROM consumed_scoring_events),
(SELECT count(*) FROM consumed_scoring_events c JOIN transactions t ON t.id=c.transaction_id AND t.id=c.event_id)
FROM scoring_outbox"""


class Stack:
    def __init__(self):
        self.project = "fraud-w2-" + uuid.uuid4().hex[:16]
        password = secrets.token_hex(24)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("FRAUD_", "COMPOSE_"))}
        self.env.update(
            COMPOSE_PROJECT_NAME=self.project,
            COMPOSE_DISABLE_ENV_FILE="1",
            COMPOSE_PARALLEL_LIMIT="1",
            FRAUD_POSTGRES_PASSWORD=password,
            FRAUD_ADMIN_TOKEN=secrets.token_hex(24),
            FRAUD_EXPLORATION_SALT=secrets.token_hex(32),
            FRAUD_DATABASE_URL=f"postgresql+asyncpg://fraud:{password}@postgres:5432/fraud",
        )
        self.ids = {}
        self.stream = False
        self.meta = {"project": self.project, "containers": {}}

    def run(self, *args, document=None):
        return docker(self.env, *args, document=document)

    def compose(self, *args):
        return self.run("compose", "-f", RELEASE, "-f", "-", *args, document=CONFIG)

    def __enter__(self):
        print(self.project, flush=True)
        return self

    def __exit__(self, *exc):
        try:
            self.compose("down", "--volumes", "--remove-orphans")
        finally:
            self.leftovers = [
                len(self.run(*cmd, "--filter", "label=com.docker.compose.project=" + self.project, "-q").split())
                for cmd in (("ps", "-a"), ("volume", "ls"), ("network", "ls"))
            ]
            self.meta["leftovers"] = self.leftovers
            print(self.project, self.leftovers, flush=True)
            if any(self.leftovers):
                raise RuntimeError("Docker leftovers")

    def images(self, build=False):
        if build:
            self.run("compose", "-f", RELEASE, "build")
        images = {}
        for role, limit in (("backend", 400000000), ("worker", 150000000)):
            obj = json.loads(self.run("image", "inspect", IMAGES[role]))[0]
            user = obj["Config"]["User"]
            if obj["Size"] >= limit or user.split(":")[0] != "10001":
                raise RuntimeError(f"Image gate failed {role} {obj['Size']} {user}")
            images[role] = {"bytes": obj["Size"], "user": user, "id": obj["Id"]}
        return images

    def inspect(self, service, cid):
        obj = json.loads(self.run("inspect", cid))[0]
        mounts = obj["Mounts"]
        if any(m["Type"] == "bind" for m in mounts) or not obj["HostConfig"]["ReadonlyRootfs"]:
            raise RuntimeError(f"Unsafe mounts or filesystem on {service}")
        if service in ("postgres", "redis"):
            dest, suffix = ("/var/lib/postgresql/data", "pg_disk") if service == "postgres" else ("/data", "redis_disk")
            if obj["HostConfig"]["PortBindings"] or not any(
                m["Destination"] == dest and m["Type"] == "volume" and m["Name"] == self.project + "_" + suffix
                for m in mounts
            ):
                raise RuntimeError("Invalid disk profile")
        if (
            service in ("backend", "stream-consumer", "outbox-relay", "client")
            and obj["Config"]["User"].split(":")[0] != "10001"
        ):
            raise RuntimeError("Wrong UID")
        self.meta["containers"][service] = {
            "read_only": True,
            "binds": 0,
            "user": obj["Config"]["User"],
            "image": obj["Image"],
        }

    def start(self, stream=False):
        self.stream = stream

        def up(*services):
            self.compose("up", "--no-build", "--pull", "never", "--wait", "--wait-timeout", "90", "-d", *services)

        db = ["postgres", "redis"] + (["redpanda"] if stream else [])
        apps = ["backend"] + (["outbox-relay", "stream-consumer"] if stream else [])
        up(*db)
        self.compose("run", "--rm", "--no-deps", "backend", "alembic", "-c", "backend/alembic.ini", "upgrade", "head")
        up(*apps)
        for name in db + apps:
            cid = self.compose("ps", "-q", name)
            self.ids[name] = cid
            self.inspect(name, cid)
        self.meta["revision"] = self.sql("SELECT version_num FROM alembic_version")
        if not self.meta["revision"].startswith("0010") or self.sql("SHOW fsync; SHOW synchronous_commit").split() != [
            "on",
            "on",
        ]:
            raise RuntimeError("Wrong release or WAL settings")

    def sql(self, sql):
        return self.run(
            "exec",
            self.ids["postgres"],
            "psql",
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            "fraud",
            "-d",
            "fraud",
            "-Atc",
            sql,
        )

    def counts(self):
        keys = ["tx", "unique", "predictions", "outbox", "projected", "shadow", "published", "consumed", "matched"]
        return dict(zip(keys, map(int, self.sql(COUNTS).split("|")), strict=True))

    def drain(self, expected):
        deadline = time.monotonic() + 110
        while True:
            counts = self.counts()
            if all(n == expected for n in list(counts.values())[: 9 if self.stream else 6]):
                return counts
            if time.monotonic() > deadline:
                raise RuntimeError(f"Drain mismatch {expected=} {counts=}")
            time.sleep(0.5)

    def python(self, source, service="backend"):
        return json.loads(self.run("exec", "-i", self.ids[service], "python", "-", document=source))

    def sample(self):
        sample = self.python(SAMPLE)
        if (
            sample["limit"] != LIMIT
            or not sample["enabled"]
            or len(sample["rss"]) != 3
            or sample["redis"] >= 0.85 * LIMIT
        ):
            raise RuntimeError(f"Resource guard {sample}")
        return sample

    def load(self, *args, close_conn=False):
        source = Path(__file__).with_name("soak_client.py").read_text(encoding="utf-8")
        source += f"\nprint(json.dumps(traffic(*{args!r}, close_conn={close_conn!r})))\n"
        if args[0] not in ("pilot", "soak"):
            return self.python(source)
        name = self.project + "-client"
        started = time.monotonic()
        samples = []
        try:
            cid = self.run(
                "run",
                "-d",
                "--name",
                name,
                "--read-only",
                "--network",
                self.project + "_default",
                "--security-opt",
                "no-new-privileges:true",
                "--cap-drop=ALL",
                IMAGES["backend"],
                "python",
                "-c",
                source,
            )
            self.inspect("client", cid)
            while self.run("inspect", "-f", "{{.State.Running}}", cid) == "true":
                elapsed = time.monotonic() - started
                if elapsed > args[1] / args[3] + args[5] + 120:
                    raise TimeoutError("Load deadline")
                if not samples or elapsed >= samples[-1]["second"] + 10:
                    samples.append({"second": round(elapsed, 2), **self.sample()})
                time.sleep(1)
            result = json.loads(self.run("logs", cid))
            result["samples"] = samples
            return result
        finally:
            self.run("rm", "-f", name)


def metrics(path):
    path = path.resolve()
    if path.parent != Path(tempfile.gettempdir()).resolve() or path.suffix != ".json":
        raise ValueError("Use a JSON file in the system temporary directory")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def accepted(result):
    return result["ok"] + (result["warm"] or {}).get("ok", 0)


def measure(stack, args, data):
    if args.uncapped_check:
        total = 0
        for c in (25, 50):
            result = stack.load(f"disk-{c}", 150, c, 0, 0, 20)
            total += accepted(result)
            result["drain"] = stack.drain(total)
            data[f"disk{c}"] = result
        return
    pilot = bool(args.pilot_txs)
    name = "pilot" if pilot else "soak"
    count = args.pilot_txs or args.duration_sec * args.target_rps
    initial = stack.sample()
    result = stack.load(
        name,
        count,
        args.concurrency,
        args.target_rps,
        0 if pilot else args.duration_sec,
        0 if pilot else args.warmup_sec,
    )
    result.update(
        start=initial,
        concurrency=args.concurrency,
        rate=args.target_rps,
        duration=0 if pilot else args.duration_sec,
        warmup=0 if pilot else args.warmup_sec,
    )
    result["drain"] = stack.drain(accepted(result))
    result["end"] = stack.sample()
    if pilot:
        if result["ok"] != count:
            raise RuntimeError("Incomplete pilot")
        result.update(projection(initial, result["end"], count))
    data[name] = result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--render-only", type=Path)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--pilot-txs", type=int, choices=[10000])
    mode.add_argument("--uncapped-check", action="store_true")
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--concurrency", type=int, default=25)
    parser.add_argument("--duration-sec", type=int, default=120)
    parser.add_argument("--warmup-sec", type=int, default=30)
    parser.add_argument("--target-rps", type=int, default=100)
    args = parser.parse_args(argv)
    if args.render_only:
        report = render(json.loads(args.render_only.read_text(encoding="utf-8")))
        REPORT.write_text(report, encoding="utf-8", newline="\n")
        return
    if not args.out_json or not (
        1 <= args.concurrency <= 50
        and 1 <= args.target_rps <= 200
        and 1 <= args.duration_sec <= 1800
        and 0 <= args.warmup_sec <= 300
        and (args.duration_sec + args.warmup_sec) * args.target_rps <= 315000
    ):
        parser.error("Specify --out-json and a bounded profile")
    data = metrics(args.out_json)
    if args.build:
        data = {}
    elif not (args.pilot_txs or args.uncapped_check) and not data.get("pilot", {}).get("safe"):
        raise SystemExit("Soak blocked by capacity guard. Run the pilot first.")
    with Stack() as stack:
        images = stack.images(args.build)
        if args.build:
            data["images"] = images
        elif images != data.get("images"):
            raise RuntimeError("Rebuild and repeat the pilot for this release")
        else:
            stack.start()
            measure(stack, args, data)
    data.setdefault("runs", []).append(stack.meta)
    save(args.out_json, data)
    for name, row in data.items():
        if name != "runs":
            print(name, {k: v for k, v in row.items() if k not in ("buckets", "samples", "warm")})


def render(data):
    lines = ["# v3.4 release verification on disk-backed storage", ""]

    def section(title):
        lines.extend(["", "## " + title, ""])

    def table(header, rows):
        def row(values):
            return "| " + " | ".join(str(v) if v is not None else "n/a" for v in values) + " |"

        lines.extend([row(header), row(["---"] * len(header)), *(row(r) for r in rows), ""])

    runs = data.get("runs", [])
    if "images" in data:
        section("Packaged release · L1_RUNTIME")
        table(
            ["Image", "Bytes", "UID:GID", "Image ID"],
            [(k, v["bytes"], v["user"], v["id"]) for k, v in data["images"].items()],
        )
        lines.append(
            "Each workload uses a fresh project, PostgreSQL and Redis AOF named volumes, no database host ports, "
            "and synchronous WAL with fsync enabled. The coordinator checks live mounts and root filesystem flags."
        )
        lines.append("")
        table(
            ["Project", "Revision", "Read-only containers", "Bind mounts", "Remaining containers / volumes / networks"],
            [
                (
                    r["project"],
                    r.get("revision", "build"),
                    ", ".join(sorted(r["containers"])) or "n/a",
                    sum(c["binds"] for c in r["containers"].values()),
                    r["leftovers"],
                )
                for r in runs
            ],
        )
    section("H16 · Pending-age index and write cost")
    lines.extend(
        [
            (
                "Wave 1 measured the oldest pending row with EXPLAIN (ANALYZE, BUFFERS) on 202,000 rows "
                "with 2,000 pending. The partial index reduced median shared buffers from 2,010 to 3, median time "
                "from 1.5365 to 0.046 ms and p95 from 1.835 to 0.054 ms. It occupied 65,536 bytes with zero heap fetches."
            ),
            "",
            (
                "One uncapped run per level, 20 warmups and 150 measured attempts. "
                "Both latency and goodput use HTTP 200. The [v3.0.0 medians](latency-benchmark-report.md) cover three runs. "
                "These differences include host load, admission, client and release changes. Isolated index DML cost remains NOT_VERIFIED."
            ),
            "",
        ]
    )
    rows = []
    for c, rps, ms in ((25, 259.55, 112.438), (50, 291.022, 213.925)):
        if d := data.get(f"disk{c}"):
            rows.append(
                (
                    c,
                    d["warm"]["ok"],
                    d["ok"],
                    d["503"],
                    d["500"],
                    d["other"],
                    rps,
                    d["goodput"],
                    f"{100 * (d['goodput'] / rps - 1):+.2f}%",
                    ms,
                    d["p95"],
                )
            )
    if rows:
        table(
            [
                "c",
                "Warm 200",
                "200",
                "503",
                "500",
                "Other",
                "v3.0 RPS",
                "0010 RPS",
                "Change",
                "v3.0 p95 ms",
                "0010 p95 ms",
            ],
            rows,
        )
    section("H17 · Capacity and sustained load")
    pilot = data.get("pilot", {})
    if "forecast" in pilot:
        lines.extend(
            [
                (
                    f"Pilot with {pilot['ok']:,} committed transactions at c={pilot['concurrency']}. "
                    f"Redis grew by {pilot['bytes_tx']:.3f} bytes/tx and WAL by {pilot['wal_mb_tx']:.8f} MB/tx. "
                    f"Linear projection including initial memory for 315,000 transactions is {pilot['forecast']:,.0f} bytes "
                    f"({100 * pilot['forecast'] / LIMIT:.2f}% of 384 MiB). The 85% limit is {LIMIT * 0.85:,.1f} bytes. "
                    f"Capacity guard {'passed' if pilot['safe'] else 'blocked the soak'}."
                ),
                "",
            ]
        )
    s = data.get("soak")
    verdict = "Long-Horizon NOT_VERIFIED"
    if (
        s
        and s["warm"]
        and s["ok"] == s["duration"] * s["rate"]
        and s["warm"]["ok"] == s["warmup"] * s["rate"]
        and all(phase[k] == 0 for phase in (s, s["warm"]) for k in ("degraded", "500", "503", "other"))
        and all(v is not None and abs(v) <= 20 for v in (s["drift_pct"]["p95"], s["drift_pct"]["p99"]))
        and s["drain"]["projected"] == accepted(s)
    ):
        if (s["duration"], s["rate"], s["concurrency"], s["warmup"]) == (120, 100, 25, 30):
            verdict = "**PARTIAL / SMOKE_VERIFIED** · Long-Horizon NOT_VERIFIED"
        elif s["duration"] >= 900:
            verdict = "**LONG_HORIZON_VERIFIED** for the measured profile only"
    lines.append(verdict)
    if s:
        lines.extend(
            [
                "",
                (
                    f"Warmup {s['warmup']} s, then {s['duration']} s at c={s['concurrency']}, target {s['rate']} RPS. "
                    "One connection per lane. Buckets group requests by start time. "
                    "Latency percentiles cover successful requests only. Other includes transport and protocol errors."
                ),
                "",
            ]
        )
        table(
            ["Period", "200", "503", "500", "Other", "Degraded", "Goodput/s", "p50 ms", "p95 ms", "p99 ms"],
            [
                (name, *(v[k] for k in ("ok", "503", "500", "other", "degraded", "goodput", "p50", "p95", "p99")))
                for name, v in [
                    ("Warmup", s["warm"]),
                    *[(f"{30 * i}–{30 * (i + 1)} s", v) for i, v in enumerate(s["buckets"])],
                    ("Measured", s),
                ]
                if v
            ],
        )
        lines.append(
            "First to last bucket change in latency (%) · " + ", ".join(f"{k} {v}" for k, v in s["drift_pct"].items())
        )
        samples = [s["start"], *s["samples"], s["end"]]
        lines.extend(
            [
                "",
                "RSS is sorted across the three Uvicorn workers. Peaks are sampled, with each column taken independently.",
                "",
            ]
        )

        def resources(v):
            return [*v["rss"], v["redis"], v["aof"], v["pending"]]

        table(
            ["Sample", "Low KiB", "Middle KiB", "High KiB", "Redis bytes", "AOF bytes", "Pending"],
            [
                ("Initial", *resources(s["start"])),
                ("Peak", *map(max, zip(*map(resources, samples), strict=True))),
                ("Drained", *resources(s["end"])),
            ],
        )
    lines.extend(
        [
            "",
            "### Standalone long runs",
            "",
            (
                "Run from the repository root outside the verification session. "
                "Keep separate JSON files for the two profiles. Stop after any nonzero exit. Each profile repeats the pilot."
            ),
            "",
            "```powershell",
            "foreach ($run in @(@(25,1800,100,300),@(50,900,150,60))) {",
            "    $m = Join-Path ([IO.Path]::GetTempPath()) ('soak-' + [guid]::NewGuid() + '.json')",
            "    Write-Output $m",
            "    uv run --frozen --all-groups python scripts/benchmark_soak.py --build --out-json $m",
            "    if ($LASTEXITCODE) { throw 'Build failed' }",
            "    uv run --frozen --all-groups python scripts/benchmark_soak.py --pilot-txs 10000 --out-json $m",
            "    if ($LASTEXITCODE) { throw 'Pilot failed' }",
            "    uv run --frozen --all-groups python scripts/benchmark_soak.py --concurrency $run[0] --duration-sec $run[1] --target-rps $run[2] --warmup-sec $run[3] --out-json $m",
            "    if ($LASTEXITCODE) { throw 'Soak blocked or failed' }",
            "}",
            "```",
        ]
    )
    section("H18–H20 · Defensive recovery and integrity")
    rows = []
    for key in ("h18", "h19", "h20a", "h20b", "h20c-relay", "h20c-consumer"):
        if key not in data:
            continue
        r = data[key]
        extra = 0
        if key == "h18":
            detail = f"{r['matching_history']}/1000 matching card histories, {r['identical_retries']}/70 byte-identical retries"
            extra = r["retry_500"]
        elif key == "h19":
            detail = f"ZCARD {r['zcard']}. " + ", ".join(
                f"{i} features {r[i]['features']} vs SQL {r[i]['sql']}" for i in ("501", "502")
            )
        elif key == "h20a":
            extra = r["recovery"]["500"] + r["probe"]["500"]
            detail = (
                f"{r['seconds']} s pause, {r['degraded']}/{r['ok']} degraded. "
                + " → ".join(
                    f"{k} × {r['transitions'][k]}"
                    for k in ("velocity_open", "velocity_half_open", "velocity_recovered")
                )
                + f". Recovery {r['recovery']['ok']}/80 OK ({r['recovery']['degraded']} degraded), final {r['probe']['degraded']}/{r['probe']['ok']} degraded. "
                + f"AOF {r['aof']:,} bytes"
            )
            if "final" in r:
                states = ("velocity_open", "velocity_half_open", "velocity_recovered")
                counts = ["/".join(str(r[phase][k]) for k in states) for phase in ("before", "after")]
                pid = "PID recovery checked" if r["pid"] else "No PID in breaker logs"
                detail += (
                    f". Open/half-open/recovered before and after unpause {counts[0]} and {counts[1]}. "
                    f"Connection: close, final opens {r['final']['velocity_open']}. {pid}."
                )
        else:
            detail = f"{r['seconds']} s offline, backlog {r['backlog']}, offsets [committed, end] {r['offsets']}"
        rows.append([key, r["ok"], r["503"], r["500"] + extra, r["other"], detail, "PASS" if r["pass"] else "FAIL"])
    if rows:
        table(["Scenario", "Primary 200", "503", "All 500", "Other", "Observation", "Verdict"], rows)
        lines.extend(
            [
                (
                    "H18 delays event time for 10% of requests by 1–120 seconds. SQL checks count and amount "
                    "in the prior hour and day using only earlier commits with strictly earlier timestamps. "
                    "Fifty serial retries and twenty concurrent retries of one key are additional to primary requests."
                ),
                "",
                (
                    "H19 sends 500 distinct cards on one device, then checks the boundary and a second probe above the cap. "
                    "Both count and distinct-card features must equal SQL history even when Redis stores only 500 members."
                ),
                "",
                (
                    "H20-A checks X-Fraud-Degraded-Mode and the ordered breaker log sequence across the backend. "
                    "Without PID fields, fresh connections test service recovery without proving individual worker coverage. "
                    "H20-B pauses Redpanda. H20-C restarts the relay and consumer separately. "
                    "Backlog measures unpublished rows for broker and relay, unconsumed rows for the sink. "
                    "Offset checks use scored-sink-v1 without joining the subscription."
                ),
            ]
        )
    section("Post-drain reconciliation · L1_RUNTIME")
    lines.extend(
        [
            (
                "Counts are cumulative within each stack, including warmups. Only the streaming stack runs the relay and sink. "
                "Matched events require event_id = transaction_id = transactions.id. Business deduplication does not imply exactly-once broker delivery."
            ),
            "",
        ]
    )
    rows = []
    for name in ("disk25", "disk50", "pilot", "soak", "h18", "h19", "h20a", "h20b", "h20c-relay", "h20c-consumer"):
        r = data.get(name)
        if isinstance(r, dict) and "drain" in r:
            d = r["drain"]
            rows.append(
                [
                    name,
                    *(d[k] for k in ("tx", "unique", "predictions", "outbox", "projected", "shadow")),
                    *(
                        [d["published"], d["consumed"], d["matched"]]
                        if name.startswith(("h20b", "h20c"))
                        else ["–"] * 3
                    ),
                ]
            )
    if rows:
        table(
            ["Stage", "Tx", "Keys", "Predictions", "Outbox", "Projected", "Shadow", "Published", "Consumed", "Matched"],
            rows,
        )
    section("Evidence limits")
    lines.append(
        "Local Docker evidence covers the measured intervals only. The ML Test Score audit "
        "reports 3.0 overall (Model 2 = 0, Model 4 = 0.5, Model 6 = 1.0). "
        "All five production observation gaps remain NOT_VERIFIED. These drills provide no production duration or label evidence."
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
