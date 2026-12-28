"""Rebuild the two-hop model from pinned HotpotQA. Training is optional."""

import argparse
import json
from pathlib import Path

import numpy as np
from eval_public import sample
from evidroute.pairs import _predict, features

# All fitting and calibration examples come from the first official training shard.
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


def _group(row):
    q, d = row
    # Pair order is lexicographic. Train on the complete pool, two distractor
    # pairs and every single-gold pair from both partial pools.
    return np.array(
        features(q, d[:5])[:7]
        + features(q, d[2:])[:2]
        + features(q, [d[0], *d[2:6]])[:4]
        + features(q, d[1:6])[:4]
    )


def train(rows):
    # Only the first pair in each group contains both gold titles.
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=6) as pool:
        x = np.concatenate(list(pool.map(_group, (rows[i] for i in TRAIN), chunksize=100)))
    y = np.zeros(len(x), dtype=np.int32)
    y[::17] = 1
    model = build(np.asarray(x), y)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    valid = sample(args.validation, VALIDATION_SIZE)
    excluded = {doc.partition("\n")[0] for _, docs in valid for doc in docs}
    fitted = train(sample(args.dataset, TRAIN.stop, split="training", exclude=excluded))
    args.output.write_text(json.dumps(fitted, separators=(",", ":")) + "\n", encoding="utf8")
