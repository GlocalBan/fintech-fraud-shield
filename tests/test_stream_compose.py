import json

from scripts.verify_compose import BASE, RELEASE, compose


def test_stream_compose():
    for args in (BASE, RELEASE):
        config = json.loads(compose(args, ["--format", "json"]))
        services = config["services"]
        for name in ("postgres", "redis"):
            assert not services[name].get("ports")
        for service in services.values():
            for volume in service.get("volumes", []):
                assert volume["type"] == "volume" and volume["source"] in config["volumes"]
        for name in ("postgres", "redis", "backend", "redpanda"):
            assert services[name]["healthcheck"]["test"][0] in ("CMD", "CMD-SHELL")
        assert services["backend"]["user"] == "10001:10001"
        assert services["backend"]["read_only"]
    assert services["backend"]["environment"]["FRAUD_REQUIRE_ADMIN_TOKEN"] == "true"
    for name in ("outbox-relay", "stream-consumer"):
        worker = services[name]
        assert worker["read_only"] and worker["user"] == "10001:10001"
        assert not worker.get("ports") and not worker.get("volumes")
        assert worker["command"] == ["python", "-m", "backend.app.workers." + name.replace("-", "_")]


def test_worker_image():
    from conftest import docker

    tag = "fintech-fraud-shield/worker:local"
    docker("build", "-f", "infra/Dockerfile.worker", "-t", tag, ".")
    assert int(docker("image", "inspect", "--format", "{{.Size}}", tag)[1]) < 150_000_000
    args = ("run", "--rm", "--read-only", "--network", "none", tag, "python")
    docker(
        *args,
        "-c",
        "import aiokafka, os, importlib.metadata as m, importlib.util as u; assert os.getuid()==10001; "
        "assert all(u.find_spec(name) is None for name in "
        "'evidently pandas scipy fastapi uvicorn onnxruntime numpy'.split()); "
        "assert {d.name.lower().replace('_','-') for d in m.distributions()} == "
        "set('aiokafka annotated-types asyncpg greenlet pydantic pydantic-core pyyaml sqlalchemy "
        "typing-extensions typing-inspection'.split())",
    )
    for module in ("outbox_relay", "stream_consumer"):
        assert "--once" in docker(*args, "-m", "backend.app.workers." + module, "--help")[1]
