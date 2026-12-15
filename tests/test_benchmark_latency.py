import pytest


def test_benchmark_gate():
    from scripts.benchmark_latency import options, verdict

    for invalid in (["--samples", "99"], ["--runs", "1"], ["--warmup", "0"], ["--threshold-ms", "nan"]):
        with pytest.raises(SystemExit):
            options(invalid)
    assert verdict([39.0, 39.9], 40) == 0
    assert verdict([39.0, 40.0], 40) == 1
    assert verdict([41.0, 38.0], 40) == 1
