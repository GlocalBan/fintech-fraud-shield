"""Render both Compose models without starting containers or reading project env files."""
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMAND_TIMEOUT_SEC = 180
MIB = 1024 ** 2
PROFILES = ["--profile", "core", "--profile", "mlops", "--profile", "full"]
BASE = ["-f", "infra/docker-compose.yml", *PROFILES]
RELEASE = ["-f", "infra/docker-compose.release.yml"]
LIMITS = {"postgres": 512, "redis": 512, "backend": 1024, "frontend": 1024,
          "mlflow": 768, "redpanda": 1024, "prometheus": 384, "grafana": 384}
WORKERS = {"outbox-relay": 256, "stream-consumer": 256}
BY_PROFILE = {"core": 3072, "mlops": 768, "full": 1792}


def compose(args, output):
    env = {**os.environ, "COMPOSE_DISABLE_ENV_FILE": "1", "FRAUD_POSTGRES_PASSWORD": "",
           "FRAUD_DATABASE_URL": "postgresql+asyncpg://postgres/fraud",
           "FRAUD_ADMIN_TOKEN": secrets.token_hex(24), "FRAUD_EXPLORATION_SALT": secrets.token_hex(32)}
    process = subprocess.Popen(
        ["docker", "compose", *args, "config", *output],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
    )
    try:
        stdout, stderr = process.communicate(timeout=COMMAND_TIMEOUT_SEC)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    print(f"docker compose {' '.join(args)} config {' '.join(output)} exit={process.returncode}")
    if stderr:
        print(stderr, end="", file=sys.stderr)
    if process.returncode:
        raise SystemExit(process.returncode)
    return stdout


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def main():
    compose(BASE, ["--quiet"])
    missing = subprocess.run(
        ["docker", "compose", *RELEASE, "config", "--quiet"], cwd=ROOT, encoding="utf-8",
        env={**os.environ, "COMPOSE_DISABLE_ENV_FILE":"1", "FRAUD_ADMIN_TOKEN":"", "FRAUD_EXPLORATION_SALT":secrets.token_hex(32),
             "FRAUD_DATABASE_URL":"postgresql+asyncpg://postgres/fraud"},
        timeout=COMMAND_TIMEOUT_SEC, capture_output=True, check=False,
    )
    require(missing.returncode != 0 and "FRAUD_ADMIN_TOKEN" in missing.stderr,
            "Release must reject an empty FRAUD_ADMIN_TOKEN")
    no_salt = subprocess.run(
        ["docker", "compose", *RELEASE, "config", "--quiet"], cwd=ROOT, encoding="utf-8",
        env={**os.environ, "COMPOSE_DISABLE_ENV_FILE":"1", "FRAUD_ADMIN_TOKEN":secrets.token_hex(24),
             "FRAUD_EXPLORATION_SALT":"", "FRAUD_DATABASE_URL":"postgresql+asyncpg://postgres/fraud"},
        timeout=COMMAND_TIMEOUT_SEC, capture_output=True, check=False,
    )
    require(no_salt.returncode != 0 and "FRAUD_EXPLORATION_SALT" in no_salt.stderr,
            "Release must reject an empty FRAUD_EXPLORATION_SALT")
    compose(RELEASE, ["--quiet"])
    dev = json.loads(compose(BASE, ["--format", "json"]))["services"]
    release = json.loads(compose(RELEASE, ["--format", "json"]))["services"]
    limits=LIMITS | WORKERS
    require(dev.keys() == LIMITS.keys() and release.keys()==limits.keys(),"Missing or unexpected Compose service")
    auth=release["backend"]["environment"]
    rate=float(auth["FRAUD_EXPLORATION_RATE"])
    require(rate == float(os.environ.get("FRAUD_EXPLORATION_RATE") or "0.03") and 0 <= rate <= 0.05,
            "Release exploration rate must be in [0, 0.05], default 0.03")
    require(len(auth.get("FRAUD_EXPLORATION_SALT") or "")>=16,
            "Release must configure bounded exploration")
    require(auth.get("FRAUD_REQUIRE_ADMIN_TOKEN")=="true" and len(auth.get("FRAUD_ADMIN_TOKEN") or "")>=16,
            "Release backend must enforce admin credentials")
    for name in WORKERS:
        worker=release[name]
        require(worker["user"]=="10001:10001" and worker["build"]["dockerfile"]=="infra/Dockerfile.worker"
                and worker["command"]==["python","-m","backend.app.workers."+name.replace("-","_")],
                f"{name}: incorrect worker runtime")
    require({name: int(service["mem_limit"]) for name, service in dev.items()}
            == {name: limit * MIB for name, limit in LIMITS.items()}, "Incorrect development memory limits")
    totals = {profile: sum(LIMITS[name] for name, s in dev.items() if profile in s["profiles"]) for profile in BY_PROFILE}
    require(totals == BY_PROFILE and all(len(s["profiles"]) == 1 for s in dev.values()), "Incorrect Compose profile limits")
    command = dev["redpanda"]["command"]
    require(command[command.index("--memory") + 1] == "512M" and command[command.index("--smp") + 1] == "1",
            "Incorrect Redpanda resource flags")

    for services in (dev, release):
        for name in ("postgres", "redis"):
            require(not services[name].get("ports"), f"{name}: unexpected host port")
        for name in ("postgres", "redis", "backend", "redpanda"):
            check = services[name].get("healthcheck", {})
            require(not check.get("disable") and check.get("test", ["NONE"])[0] in ("CMD", "CMD-SHELL"),
                    f"{name}: missing healthcheck")
        require(services["backend"]["user"] == "10001:10001" and services["backend"]["read_only"],
                "Backend must run read-only as UID 10001")
        for service in services.values():
            require(all(v["type"] == "volume" and v.get("source") for v in service.get("volumes", [])),
                    "Only named volumes allowed")
    for name, service in release.items():
        require(int(service["mem_limit"]) == limits[name] * MIB, f"{name}: incorrect release memory limit")
        require(not service.get("volumes"), f"{name}: release service mount was not reset")
        require(service["read_only"] and service["user"].split(":")[0].isdigit()
                and int(service["user"].split(":")[0]) > 0 and service["tmpfs"]
                and "ALL" in service["cap_drop"] and "no-new-privileges:true" in service["security_opt"],
                f"{name}: missing release hardening")
        if name != "frontend":
            require(not service.get("ports"), f"{name}: unexpected host port in release")
    print("Compose profile memory (MiB): core=3072, mlops=768, full=1792, total=5632")
    print("Release model has zero bind mounts and zero DB host ports.")


if __name__ == "__main__":
    main()
