"""Time dense float64 batches with the same caller-supplied thread limits."""

import argparse
import json
import os
import platform
from statistics import median

import numpy as np
from matrix import compare


def run():
    limits = {
        k: os.environ.get(k, "auto")
        for k in (
            "RAYON_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
        )
    }
    return dict(
        limits=limits,
        arch=platform.machine(),
        system=platform.system(),
        numpy=np.__version__,
        dimension=768,
        seed=123,
        units="microseconds per batch [p50, p99]",
        measurements={
            n: {count: compare(n, count) for count in (1, 4, 16, 64, 256, 1024)} for n in (5, 32)
        },
    )


def repeated():
    """Nine rounds to expose sensitivity to short-running kernels."""
    return {
        f"{n}x{count}": [compare(n, count) for _ in range(9)]
        for n in (5, 32)
        for count in (4, 1024)
    }


def summarize(rounds):
    summary = {}
    for key, times in rounds.items():
        ratios = [t["qr"][0] / t["rust"][0] for t in times]
        summary[key] = {
            "median_speedup": round(median(ratios), 2),
            "range": [round(min(ratios), 2), round(max(ratios), 2)],
            "rounds_at_least_20x": sum(r >= 20 for r in ratios),
        }
    return {"summary": summary, "rounds": rounds}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true", help="Repeat two batch sizes nine times")
    print(json.dumps(summarize(repeated()) if parser.parse_args().repeat else run(), indent=2))
