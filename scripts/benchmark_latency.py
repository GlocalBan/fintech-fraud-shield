"""Controlled ASGI benchmark against disposable PostgreSQL and Redis. Exit 1 on any p95 miss."""

import argparse
import asyncio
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
    args = parser.parse_args(argv)
    if args.samples < 100 or args.runs < 2 or args.warmup < 1:
        parser.error("Require samples >= 100, runs >= 2 and warmup >= 1")
    if not math.isfinite(args.threshold_ms) or args.threshold_ms <= 0:
        parser.error("Threshold must be positive and finite")
    return args


def verdict(p95s, threshold):
    return 0 if p95s and all(p < threshold for p in p95s) else 1


async def measure(settings, args):
    import httpx
    from test_scoring_acid_and_locks import post, set_rule

    from backend.app.main import create_app

    app = create_app(settings)
    samples = []
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        (await client.get("/readyz")).raise_for_status()
        await set_rule(client, "FORCE_REVIEW", "REVIEW", 200)
        await set_rule(client, "HARD_BLOCK", "BLOCK", 300)
        cases = [("APPROVE", 120), ("REVIEW", 200), ("BLOCK", 300)]
        for run in range(args.runs):
            for action, amount in cases:
                timings = []
                for i in range(args.warmup + args.samples):
                    key = f"perf-{run}-{action}-{i}"
                    start = perf_counter_ns()
                    async with asyncio.timeout(180):
                        response = await post(client, key, amount)
                    elapsed = (perf_counter_ns() - start) / 1e6
                    response.raise_for_status()
                    if response.json()["decision"] != action:
                        raise ValueError("Unexpected scoring decision")
                    if i >= args.warmup:
                        timings.append(elapsed)
                p95 = float(np.percentile(timings, 95))
                samples.append(p95)
                print(f"run={run + 1} {action} n={args.samples} p95={p95:.3f} ms", flush=True)
            cases = cases[1:] + cases[:1]
    return verdict(samples, args.threshold_ms)


def main():
    args = options()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "tests")]
    from conftest import _compose_stack
    from test_scoring_acid_and_locks import scoring_stack

    with scoring_stack(_compose_stack) as settings:
        return asyncio.run(measure(settings, args))


if __name__ == "__main__":
    sys.exit(main())
