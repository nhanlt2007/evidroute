"""Post-hoc threshold diagnostic for the fixed 1.5 model, independent of pin_pair."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from eval_pairs import STRICT_ALPHA
from eval_public import sample
from evidroute import select_pair
from train_pairs import VALIDATION_SIZE, remaining


def frontier(hits, releases, total):
    """Sweep tied p-values together. Both target inequalities are strict."""
    cited = accepted = 0
    best_hits, best_refused = 0, None
    for cutoff in sorted(hits.keys() | releases.keys()):
        cited += hits[cutoff]
        accepted += releases[cutoff]
        if 100 * (total - accepted) > 98 * total:
            best_hits = max(best_hits, cited)
        if 100 * cited > 90 * total:
            best_refused = max(best_refused or 0, total - accepted)
    return dict(
        denominator=total, hits_above_98_refusal=best_hits, refusals_above_90_recall=best_refused
    )


def interval(counts):
    """Resample whole questions so the two missing-source trials stay together."""
    a = np.asarray(counts, dtype=np.float64)
    rng = np.random.default_rng(42)
    means = []
    for _ in range(100):
        samples = rng.integers(0, len(a), size=(100, len(a)))
        means.extend(a[samples].mean(axis=1) * 50)
    return np.round(np.percentile(means, [2.5, 97.5]), 2).tolist()


def _measure(chunk):
    hits, releases = Counter(), Counter()
    policies = {"default": {}, "strict": {"partial_alpha": STRICT_ALPHA}}
    measurements = {k: {"refusal": [], "recall": []} for k in policies}
    for i, (question, docs) in chunk:
        for counters in measurements.values():
            counters["refusal"].append(0)
            counters["recall"].append(0)
        for trial, pool in enumerate((range(5), [0, 2, 3, 4, 5], [1, 2, 3, 4, 5])):
            ids = np.random.default_rng(2027 + i).permutation(pool)
            # Keep the no-source gate fixed. With 1,000 nulls, 0.999999
            # includes every attainable partial p-value strictly below 1.
            decision = select_pair(question, [docs[k] for k in ids], partial_alpha=0.999999)
            for key, options in policies.items():
                result = select_pair(question, [docs[k] for k in ids], **options)
                if trial:
                    measurements[key]["refusal"][-1] += int(result.abstain)
                else:
                    measurements[key]["recall"][-1] += sum(
                        int(ids[j] < 2) for j in result.indices
                    )
            if decision.abstain:
                continue
            if trial:
                releases[decision.partial_p_value] += 1
            else:
                hits[decision.partial_p_value] += sum(int(ids[j] < 2) for j in decision.indices)
    return hits, releases, measurements


def sweep(rows, workers=1, *, extra=()):
    indexed = list(enumerate(extra)) + list(enumerate(rows))
    if workers == 1:
        hits, releases, measurements = _measure(indexed)
    else:
        from concurrent.futures import ProcessPoolExecutor

        chunks = [indexed[i : i + 64] for i in range(0, len(indexed), 64)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = pool.map(_measure, chunks)
            hits, releases, measurements = next(results)
            for h, r, m in results:
                hits.update(h)
                releases.update(r)
                for key, counters in measurements.items():
                    for name, values in counters.items():
                        values.extend(m[key][name])
    out = frontier(hits, releases, 2 * len(indexed))
    for key, counters in measurements.items():
        out[key] = {
            name: {"count": sum(values), "ci95_pct": interval(values)}
            for name, values in counters.items()
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("validation", "train", "extra"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--pooled", action="store_true", help="Include the three 2,000-question slices"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    args = parser.parse_args()
    val = sample(args.validation, VALIDATION_SIZE)
    used = {d.partition("\n")[0] for _, docs in val for d in docs}
    training = sample(args.train, 12000, split="training", exclude=used)
    used.update(d.partition("\n")[0] for _, docs in training for d in docs)
    extra = sample(args.extra, 6000, split="extra", exclude=used)
    last = remaining(args.train, args.extra, used, extra)
    # The holdout restarts its permutation seed at zero in eval_pairs.
    # Selection is order independent. Retain the original seeds for direct replay.
    print(json.dumps(sweep(last, args.workers, extra=extra if args.pooled else ()), indent=2))
