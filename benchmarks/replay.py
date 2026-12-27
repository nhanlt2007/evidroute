"""Evaluate context alignment and token pruning, split by article before tuning."""

import argparse
import json
from pathlib import Path

import numpy as np
from evidroute import Evidence, calibrate_gap, select


def fit_cutoff(positives, negatives):
    # Positive and negative sets have identical sizes. Break ties conservatively.
    def key(t):
        return (sum(x >= t for x in positives) + sum(x < t for x in negatives), t)

    return max(
        [*positives, *negatives, float(np.nextafter(max(positives + negatives), np.inf))], key=key
    )


def report(path):
    with np.load(path, allow_pickle=False) as data:
        q, docs, article, lengths = [data[k] for k in ("queries", "docs", "articles", "counts")]
    assert q.shape == docs.shape == (240, 768)
    assert len(set(article)) == 48
    train = [i for i, a in enumerate(article) if a % 3 != 2]
    test = [i for i, a in enumerate(article) if a % 3 == 2]
    assert not set(article[train]).intersection(article[test])
    scores = q.astype(float) @ docs.astype(float).T
    ranks = np.argsort(-scores, kind="stable", axis=1)
    measurements = []
    for i, order in enumerate(ranks):
        distractors = [j for j in order if j != i][:5]

        def measure(ids, i=i):
            s = Evidence(docs[ids]).score(q[i])
            return {
                "cosine": s.cosine,
                "projection": 1 - s.residual,
                "mean": (s.cosine + 1 - s.residual) / 2,
            }

        measurements.append((measure([i, *distractors[:4]]), measure(distractors)))

    quality = {}
    for name in ("cosine", "projection", "mean"):
        t = fit_cutoff(*[[measurements[i][j][name] for i in train] for j in (0, 1)])
        quality[name] = {
            "threshold": round(t, 9),
            "accept_with_source": sum(measurements[i][0][name] >= t for i in test),
            "reject_without_source": sum(measurements[i][1][name] < t for i in test),
        }

    def run(indices, gap):
        tokens = hits = kept = 0
        for i in indices:
            top = ranks[i, :5]
            result = select(
                scores[i, top].tolist(), lengths[top].tolist(), gap=gap, budget=1_000_000
            )
            hits += int(i in top[list(result.indices)])
            tokens += result.tokens
            kept += len(result.indices)
        return dict(hits=hits, tokens=tokens, passages=kept)

    # Smallest gap retaining the gold document for every calibration hit in top 5.
    examples = []
    for i in train:
        ids = ranks[i, :5].tolist()
        examples.append((scores[i, ids], ids.index(i) if i in ids else None))
    fit = calibrate_gap(examples)
    gap = fit.gap
    assert run(train, gap)["hits"] == run(train, 2.0)["hits"]
    costs = {"top5": run(test, 2.0), "calibrated": run(test, gap), "best_only": run(test, 0.0)}
    for c in costs.values():
        c["saved_pct"] = round(100 * (1 - c["tokens"] / costs["top5"]["tokens"]), 2)
    return dict(
        calibration_queries=len(train),
        calibration_hits=fit.hits,
        test_queries=len(test),
        test_articles=len(set(article[test])),
        support=quality,
        context_gap=gap,
        context=costs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    print(json.dumps(report(parser.parse_args().dataset), indent=2))
