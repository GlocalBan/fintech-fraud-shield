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
