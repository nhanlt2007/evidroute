"""Measure single-request wall time on the original 120 development questions."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from eval_public import sample
from evidroute import select_pair
from evidroute.semantic import SemanticSelector


def measure(fn, cases):
    for q, docs in cases[:6]:
        fn(q, docs)
    timings = []
    for q, docs in cases:
        start = time.perf_counter_ns()
        fn(q, docs)
        timings.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "p50_ms": round(statistics.median(timings), 3),
        "p99_ms": round(sorted(timings)[237], 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("validation", "base", "adapter"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = sample(args.validation)
    cases = []
    for i in range(80, 200):
        q, docs = rows[i]
        for pool in (range(5), [i % 2, 2, 3, 4, 5]):
            ids = np.random.default_rng(2027 + i).permutation(pool)
            cases.append((q, [docs[j] for j in ids]))
    out = {"trees": measure(select_pair, cases)}
    for device in dict.fromkeys(("cpu", args.device)):
        selector = SemanticSelector(args.base, args.adapter, device=device)
        out[device] = measure(selector.select_pair, cases)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
