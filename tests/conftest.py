"""Isolate each live integration service in its own disposable Compose project."""

import json
import os
import secrets
import subprocess
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import pytest

COMMAND_TIMEOUT_SEC = 180
ROOT = Path(__file__).resolve().parents[1]


def docker(*args, env=None, document=None, check=True):
    process = subprocess.Popen(
        ["docker", *args],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
    )
    try:
        stdout, stderr = process.communicate(document, timeout=COMMAND_TIMEOUT_SEC)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    if check and process.returncode:
        pytest.fail(f"docker {' '.join(args)} exit={process.returncode}: {stderr}")
    return process.returncode, stdout, stderr


@pytest.fixture
def admin_token(monkeypatch):
    token = secrets.token_hex(24)
    monkeypatch.setenv("FRAUD_ADMIN_TOKEN", token)
    return token


@pytest.fixture
def compose_service():
    return _compose_service


@contextmanager
def _compose_service(name, port, service, *, variables=None):
    with _compose_stack({name: (port, service)}, variables=variables) as ports:
        yield ports[name]


@pytest.fixture(scope="module")
def compose_stack():
    return _compose_stack


@contextmanager
def _compose_stack(services, *, variables=None):
    name = "-".join(services)
    exit_code, version, error = docker("info", "--format", "{{.ServerVersion}}", check=False)
    if exit_code:
        pytest.fail(f"NOT_VERIFIED (Docker daemon unavailable, exit={exit_code}): {error.strip()}")
    project = f"fraud-{name}-{uuid4().hex[:12]}"
    env = {
        **os.environ,
        "COMPOSE_PROJECT_NAME": project,
        "COMPOSE_DISABLE_ENV_FILE": "1",
        **(variables or {}),
    }
    config = {
        key: {"ports": [{"target": port, "host_ip": "127.0.0.1"}], **service}
        for key, (port, service) in services.items()
    }
    document = json.dumps({"services": config, "volumes": {"data": {}}})

    def compose(*args, check=True):
        return docker("compose", "-f", "-", *args, env=env, document=document, check=check)

    try:
        result, _, _ = compose("up", "-d", "--wait", "--wait-timeout", "90")
        print(f"Docker {version.strip()}, isolated {name} up exit={result}")
        ports = {}
        for key, (port, _) in services.items():
            _, address, _ = compose("port", key, str(port))
            assert address.startswith("127.0.0.1:")
            ports[key] = int(address.strip().rsplit(":", 1)[1])
        yield ports
    finally:
        down, _, error = compose("down", "--volumes", "--remove-orphans", check=False)
        label = f"label=com.docker.compose.project={project}"
        leftovers = {
            kind: docker(*args, "--filter", label, "--quiet")[1].split()
            for kind, args in (
                ("containers", ("ps", "--all")),
                ("volumes", ("volume", "ls")),
                ("networks", ("network", "ls")),
            )
        }
        print(f"Compose down exit={down}, leftovers={ {kind: len(ids) for kind, ids in leftovers.items()} }")
        assert down == 0 and not any(leftovers.values()), error
