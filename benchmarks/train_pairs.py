"""Rebuild the two-hop model from pinned HotpotQA. Training is optional."""

import argparse
import json
from pathlib import Path

import numpy as np
from eval_public import sample
from evidroute.pairs import _predict, features

# The original fit and calibration slices use shard 0. Expansion uses both shards.
TRAIN = range(1000, 12000)
CALIBRATION = range(1000)
VALIDATION_SIZE = 5357


def build(x, y):
    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier(
        max_iter=325,
        l2_regularization=1,
        max_leaf_nodes=20,
        early_stopping=False,
        random_state=42,
    )
    clf.fit(x, y)
    trees = []
    for predictors in clf._predictors:
        tree = []
        for n in predictors[0].nodes:
            if n["is_leaf"]:
                tree.append([float(n["value"])])
            else:
                tree.append(
                    [
                        int(n["feature_idx"]),
                        float(n["num_threshold"]),
                        int(n["left"]),
                        int(n["right"]),
                    ]
                )
        trees.append(tree)
    model = dict(base=float(clf._baseline_prediction.item()), trees=trees)
    np.testing.assert_allclose(
        [_predict(model, row) for row in x[::101]],
        clf.decision_function(x[::101]),
        atol=1e-10,
        rtol=0,
    )
    return model


def _group(arg):
    i, (q, docs) = arg
    # Pair order is lexicographic. Cycle through full-pool negatives and
    # retain every pair containing the surviving gold in one partial pool.
    positive = features(q, docs[:5])
    partial = features(q, [docs[i % 2], *docs[2:6]])
    return np.array(
        [
            positive[0],
            positive[1 + i % 3],
            positive[4 + (i // 3) % 3],
            positive[7 + i % 3],
            *partial[:4],
        ],
        dtype=np.float32,
    )


def train(rows, extended):
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=8) as pool:
        examples = [rows[i] for i in TRAIN] + extended
        x = np.concatenate(list(pool.map(_group, enumerate(examples), chunksize=64)))
    y = np.zeros(len(x), dtype=np.int32)
    y[::8] = 1
    model = build(x, y)
    model["null"] = sorted(
        max(_predict(model, row) for row in features(rows[i][0], rows[i][1][2:]))
        for i in CALIBRATION
    )
    # One partial per question to avoid treating dependent pairs as independent.
    model["partial"] = sorted(
        max(
            _predict(model, row)
            for row in features(rows[i][0], [rows[i][1][i % 2], *rows[i][1][2:6]])
        )
        for i in CALIBRATION
    )
    return model


def remaining(train, extra, used, unseen):
    """Greedily reserve every remaining disjoint pool, shard 1 before shard 0."""
    used = set(used)
    used.update(d.partition("\n")[0] for _, docs in unseen for d in docs)
    last = sample(extra, None, split="extra", exclude=used)
    used.update(d.partition("\n")[0] for _, docs in last for d in docs)
    return last + sample(train, None, split="training", exclude=used)


def titles(rows):
    return {d.partition("\n")[0] for _, docs in rows for d in docs}


def training_rows(validation, first, second):
    # Preserve the previously published evaluation splits before expansion.
    valid = sample(validation, VALIDATION_SIZE)
    used = titles(valid)
    base = sample(first, TRAIN.stop, split="training", exclude=used)
    used.update(titles(base))
    unseen = sample(second, 6000, split="extra", exclude=used)
    last = remaining(first, second, used, unseen)
    reserved = valid + base[: CALIBRATION.stop] + unseen + last
    blocked = titles(reserved)
    known = {q for q, _ in reserved + base}
    extended = []
    for path, split in ((first, "training"), (second, "extra")):
        extended.extend(sample(path, None, split=split, exclude=blocked, skip_questions=known))
    if len(extended) != 35302 or titles(extended) & blocked:
        raise ValueError("unexpected expansion split")
    return base, extended


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extra", type=Path, required=True)
    args = parser.parse_args()
    fitted = train(*training_rows(args.validation, args.dataset, args.extra))
    args.output.write_text(json.dumps(fitted, separators=(",", ":")) + "\n", encoding="utf8")
