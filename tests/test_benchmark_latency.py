import pytest


def test_benchmark_gate():
    from scripts.benchmark_latency import options, verdict

    for invalid in (["--samples", "99"], ["--runs", "1"], ["--warmup", "0"], ["--threshold-ms", "nan"]):
        with pytest.raises(SystemExit):
            options(invalid)
    assert verdict([39.0, 39.9], 40) == 0
    assert verdict([39.0, 40.0], 40) == 1
    assert verdict([41.0, 38.0], 40) == 1


def test_both_topologies_and_profile(capsys):
    from scripts.benchmark_latency import options, report

    assert options([]).mode == "asgi"
    args = options(["--mode", "container", "--profile"])
    assert args.profile and args.mode == "container"
    with pytest.raises(SystemExit):
        options(["--mode", "local"])
    with pytest.raises(SystemExit):
        options(["--threshold-ms", "41"])
    rows = [
        {"run": run, "action": action, "total_ms": 40 if run == 2 and action == "BLOCK" else 15, "sql": 4}
        for run in range(3)
        for action in ("APPROVE", "REVIEW", "BLOCK")
        for _ in range(100)
    ]
    assert report(args, rows) == 1
    output = capsys.readouterr().out
    assert output.count("p95=") == 9 and output.count("PROFILE ") == 3
    with pytest.raises(ValueError, match="Incomplete"):
        report(args, rows[:-1])


def test_profile_is_request_scoped():
    import asyncio

    from scripts.latency_probe import _current, phase

    async def sample(name):
        row = {}
        token = _current.set(row)
        try:
            with phase(name):
                await asyncio.sleep(0)
            assert list(row) == [name] and row[name] > 0
        finally:
            _current.reset(token)

    async def check():
        async with asyncio.TaskGroup() as group:
            group.create_task(sample("redis_read"))
            group.create_task(sample("redis_write"))
        assert _current.get() is None

    asyncio.run(check())


def test_disk_load_cli():
    from scripts.benchmark_latency import options

    args = options(["--mode", "container-disk-load"])
    assert args.concurrency == [1, 10, 25, 50] and args.requests_per_level == 150 and args.warmup == 20
    for bad in ("0", "1,1", "-1", "bad"):
        with pytest.raises(SystemExit):
            options(["--mode", "container-disk-load", "--concurrency", bad])


def test_disk_fail_closed():
    from scripts.benchmark_latency import disk_ok, full_projection

    assert disk_ok([False] * 150, [False] * 150, 39)
    assert disk_ok([False], [False], 69, 70)
    assert not disk_ok([False], [False], 70, 70)
    assert not disk_ok([False], [True], 1)
    assert not disk_ok([True], [False], 2)
    assert not disk_ok([False], [False], 72)
    assert disk_ok([False] * 150, [False] * 150, 71)
    assert full_projection("680|680|680", 680)
    assert full_projection("510|510|510", 510)
    for evidence in ["510|509|510", "510|510|509", "0|0|0"]:
        assert not full_projection(evidence, 510)
