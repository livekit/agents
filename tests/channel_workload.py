"""Run with python -m tests.channel_workload --items 10000 --capacity 16."""
from __future__ import annotations

import argparse
import asyncio
import json
import platform
import random
import time

from livekit.agents.utils.aio import Chan


async def workload(capacity: int, items: int, seed: int) -> dict[str, float | int]:
    if capacity < 1 or items < 1:
        raise ValueError("positive capacity and item count required")
    chan = Chan[tuple[int, float]](maxsize=capacity)
    rng = random.Random(seed)
    received = []
    latency = []
    high_water = 0
    started = time.perf_counter()

    async def producer() -> None:
        nonlocal high_water
        try:
            for i in range(items):
                await chan.send((i, time.perf_counter()))
                high_water = max(high_water, chan.qsize())
        finally:
            chan.close()

    async def consumer() -> None:
        async for i, sent in chan:
            received.append(i)
            latency.append(time.perf_counter() - sent)
            if rng.randrange(5) == 0:
                await asyncio.sleep(0)

    tasks = [asyncio.create_task(producer()), asyncio.create_task(consumer())]
    try:
        await asyncio.gather(*tasks)
    finally:
        chan.close()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    elapsed = time.perf_counter() - started
    assert received == list(range(items))
    latency.sort()
    return {
        "seed": seed, "capacity": capacity, "items": items,
        "high_water": high_water, "seconds": elapsed,
        "throughput": items / max(elapsed, 1e-12),
        "p50_ms": latency[int((items - 1) * 0.50)] * 1000,
        "p95_ms": latency[int((items - 1) * 0.95)] * 1000,
        "p99_ms": latency[int((items - 1) * 0.99)] * 1000,
        "pending_tasks": sum(not t.done() for t in tasks),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, default=16)
    parser.add_argument("--items", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    report = asyncio.run(workload(args.capacity, args.items, args.seed))
    print(json.dumps({"python": platform.python_version(), "platform": platform.platform(),
                      **report}, indent=2))


if __name__ == "__main__":
    main()
