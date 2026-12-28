"""End-to-end replay for the optional pair verifier. Output contains only counts."""

import argparse
import itertools
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from eval_public import sample
from evidroute.semantic import (
    BASE,
    DEFAULT,
    STRICT,
    SemanticSelector,
    _checked,
    _decide,
    _prepare,
)
from frontier import frontier, interval
from train_pairs import VALIDATION_SIZE, remaining, titles


def initialize(base):
    from tokenizers import Tokenizer

    global tokenizer
    tokenizer = Tokenizer.from_buffer(
        _checked(base / "tokenizer.json", BASE["tokenizer.json"], 1 << 20)
    )


def trial(item):
    index, (question, docs) = item
    results = []
    for pool in (range(5), range(2, 7), [0, 2, 3, 4, 5], [1, 2, 3, 4, 5]):
        ids = np.random.default_rng(2027 + index).permutation(pool).tolist()
        prepared = _prepare(question, [docs[i] for i in ids], tokenizer)
        results.append((ids, prepared))
    return results


def measure(data):
    hits, releases = Counter(), Counter()
    rows = []
    for trials in data:
        counts = []
        for kind, (ids, scores) in enumerate(trials):
            best = _decide(scores, float("-inf"))
            counts.append(
                (
                    best.score if best.indices else None,
                    len([j for j in best.indices if ids[j] < 2]),
                )
            )
            if best.indices:
                if kind == 0:
                    hits[-best.score] += counts[-1][1]
                elif kind >= 2:
                    releases[-best.score] += 1
        rows.append(counts)
    out = frontier(hits, releases, len(rows) * 2)
    for mode, t in [("default", DEFAULT), ("strict", STRICT)]:

        def released(pair, cut=t):
            return pair[0] is not None and pair[0] > cut

        refused = [sum(not released(x) for x in row[2:]) for row in rows]
        recalled = [row[0][1] if released(row[0]) else 0 for row in rows]
        out[mode] = dict(
            cutoff=t,
            refusal=sum(refused),
            recall=sum(recalled),
            both_missing=sum(not released(row[1]) for row in rows),
            refusal_ci95=interval(refused),
            recall_ci95=interval(recalled),
        )
    return out


def evaluate(indexed, model, workers, base):
    data = []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(base,)) as pool:
        it = pool.map(trial, indexed, chunksize=16)
        while chunk := list(itertools.islice(it, 16)):
            flat = [entry for record in chunk for entry in record]
            scores = model._scores([group for _, group in flat])
            results = [(ids, s) for (ids, _), s in zip(flat, scores, strict=True)]
            data.extend(results[i : i + 4] for i in range(0, len(results), 4))
    return measure(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("validation", "train", "extra", "base", "adapter"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    args = p.parse_args()
    dev = sample(args.validation, VALIDATION_SIZE)
    train = sample(args.train, 12000, split="training", exclude=titles(dev))
    seen = titles(dev + train)
    extra = sample(args.extra, 6000, split="extra", exclude=seen)
    last = remaining(args.train, args.extra, seen, extra)
    indexed = itertools.chain(enumerate(extra), enumerate(last))
    selector = SemanticSelector(args.base, args.adapter, device=args.device)
    print(
        json.dumps(
            dict(
                device=args.device,
                validation=evaluate(enumerate(dev), selector, args.workers, args.base),
                pooled=evaluate(indexed, selector, args.workers, args.base),
            ),
            indent=2,
        )
    )
