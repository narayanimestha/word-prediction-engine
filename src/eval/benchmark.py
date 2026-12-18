from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from typing import TypeVar


T = TypeVar("T")


def benchmark(call: Callable[[], T], queries: int = 100) -> dict[str, float]:
    if queries < 1:
        raise ValueError("queries must be positive")
    durations: list[float] = []
    started = time.perf_counter()
    for _ in range(queries):
        request_started = time.perf_counter()
        call()
        durations.append((time.perf_counter() - request_started) * 1000)
    elapsed = time.perf_counter() - started
    durations.sort()

    def percentile(values: list[float], fraction: float) -> float:
        index = min(len(values) - 1, round((len(values) - 1) * fraction))
        return values[index]

    return {
        "p50_ms": percentile(durations, 0.50),
        "p95_ms": percentile(durations, 0.95),
        "queries_per_second": queries / elapsed,
    }
