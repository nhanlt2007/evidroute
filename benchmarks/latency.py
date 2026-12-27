"""Single-thread, warmed Python boundary. Includes converting Python lists, excludes embedding."""

import json
import math
import platform
import random
import statistics
from time import perf_counter_ns

from evidroute import Evidence, Guard, Offer, route, select


def measure(fn, n):
    for _ in range(50):
        fn()
    times = []
    for _ in range(n):
        start = perf_counter_ns()
        fn()
        times.append((perf_counter_ns() - start) / 1000)
    return {
        "n": n,
        "median_us": round(statistics.median(times), 3),
        "p95_us": round(sorted(times)[math.ceil(0.95 * n) - 1], 3),
    }


def run():
    rng = random.Random(2027)
    rows = [[rng.gauss(0.0, 1.0) for _ in range(768)] for _ in range(32)]
    model = Evidence(rows[:8])
    tracker = Guard(budget=50000, max_steps=50000)
    counter = iter(range(50000))
    batch = [(Offer(1, 150, 0.65), Offer(3 + i % 10, 950, 0.8 + i % 12 / 100)) for i in range(64)]
    return {
        "system": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "fit_8x768": measure(lambda: Evidence(rows[:8]), 500),
        "fit_32x768": measure(lambda: Evidence(rows), 100),
        "score_8x768": measure(lambda: model.score(rows[-1]), 5000),
        "reserve": measure(
            lambda: tracker.reserve(str(next(counter)), cost=1, signal=0.83), 5000
        ),
        "route_64_budget_192": measure(lambda: route(batch, budget=192, deadline_us=1000), 1000),
        "select_5": measure(
            lambda: select([0.91, 0.89, 0.73, 0.7, 0.65], [100] * 5, gap=0.05, budget=400), 5000
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
