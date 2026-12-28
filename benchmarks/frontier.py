"""Post-hoc threshold diagnostic for the fixed 1.3 model, independent of pin_pair."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from eval_pairs import remaining
from eval_public import sample
from evidroute import select_pair
from train_pairs import VALIDATION_SIZE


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


def sweep(rows):
    hits, releases = Counter(), Counter()
    for i, (question, docs) in enumerate(rows):
        for trial, pool in enumerate((range(5), [0, 2, 3, 4, 5], [1, 2, 3, 4, 5])):
            ids = np.random.default_rng(2027 + i).permutation(pool)
            # Keep the no-source gate fixed. With 1,000 nulls, 0.999999
            # includes every attainable partial p-value strictly below 1.
            decision = select_pair(question, [docs[k] for k in ids], partial_alpha=0.999999)
            if decision.abstain:
                continue
            if trial:
                releases[decision.partial_p_value] += 1
            else:
                hits[decision.partial_p_value] += sum(int(ids[j] < 2) for j in decision.indices)
    return frontier(hits, releases, 2 * len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("validation", "train", "extra"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    val = sample(args.validation, VALIDATION_SIZE)
    used = {d.partition("\n")[0] for _, docs in val for d in docs}
    training = sample(args.train, 12000, split="training", exclude=used)
    used.update(d.partition("\n")[0] for _, docs in training for d in docs)
    extra = sample(args.extra, 6000, split="extra", exclude=used)
    print(json.dumps(sweep(remaining(args.train, args.extra, used, extra)), indent=2))
