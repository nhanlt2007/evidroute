"""Replay the same 80 questions and audit the remaining questions on those articles."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from evidroute import PassageIndex
from replay import fit_cutoff

DIGEST = "f619a1eb11fb42d3ab0834259e488a65f585447ef6154437bfb7199d85161a04"


def run(dataset, features):
    raw = dataset.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("expected pinned XQuAD-vi")
    documents = []
    primary = []
    more = []
    articles = []
    for a, article in enumerate(json.loads(raw)["data"]):
        for p in article["paragraphs"]:
            i = len(documents)
            articles.append(a)
            documents.append(p["context"])
            q = min(p["qas"], key=lambda v: hashlib.sha256(v["id"].encode()).digest())
            primary.append((i, q))
            more.extend((i, v) for v in p["qas"] if q["id"] != v["id"])
    index = PassageIndex(documents)
    with np.load(features, allow_pickle=False) as f:
        queries = np.vstack([f["queries"], f["extra_queries"]]).astype(float)
        doc_scores = queries @ f["docs"].astype(float).T
        sent_scores = queries @ f["sentences"].astype(float).T
        lengths = f["counts"].tolist()
        span_counts = dict(zip(index.spans, f["sentence_counts"].tolist(), strict=True))
        if (
            not np.array_equal(f["positions"], [(s.source, s.start, s.end) for s in index.spans])
            or articles != f["articles"].tolist()
        ):
            raise ValueError("incompatible features")
    rows = primary + more
    assert len(primary) == 240 and len(rows) == len(queries) == 1190
    train = [i for i, (j, _) in enumerate(primary) if articles[j] % 3 != 2]
    original = [i for i, (j, _) in enumerate(primary) if articles[j] % 3 == 2]
    additional = [
        i for i, (j, _) in enumerate(rows) if i >= len(primary) and articles[j] % 3 == 2
    ]

    def predict(i):
        # No annotated document index, reference answers or offsets enter retrieval.
        return index.rank(rows[i][1]["question"], doc_scores[i], sent_scores[i])

    def control(i, ranking):
        gold = rows[i][0]
        distractors = [int(j) for j in np.argsort(-doc_scores[i], kind="stable") if j != gold][:5]
        return ranking.support([gold, *distractors[:4]]), ranking.support(distractors)

    threshold = float(fit_cutoff(*zip(*(control(i, predict(i)) for i in train), strict=True)))

    def evaluate(indices):
        counts = Counter()
        for i in indices:
            ranking = predict(i)
            picked = index.extract(ranking, lengths)
            selected = {v.source for v in picked}
            counts["top5_tokens"] += sum(
                lengths[j] for j in np.argsort(-doc_scores[i], kind="stable")[:5]
            )
            counts["whole_policy_tokens"] += sum(lengths[j] for j in selected)
            counts["excerpt_tokens"] += sum(span_counts.get(v, lengths[v.source]) for v in picked)
            gold, qa = rows[i]
            counts["source_hits"] += int(gold in selected)
            counts["complete_gold_passages"] += int(
                any(
                    v.source == gold and v.start == 0 and v.end == len(documents[gold])
                    for v in picked
                )
            )
            valid = []
            for ans in qa["answers"]:
                start = ans["answer_start"]
                end = start + len(ans["text"])
                if ans["text"] and documents[gold][start:end] == ans["text"]:
                    valid.append((start, end))
            counts["valid_labels"] += int(bool(valid))
            counts["span_hits"] += int(
                any(
                    v.source == gold and v.start <= a and v.end >= b
                    for v in picked
                    for a, b in valid
                )
            )
            pos, neg = control(i, ranking)
            counts["accepted_with_source"] += int(pos >= threshold)
            counts["rejected_without_source"] += int(neg < threshold)
        return {
            "queries": len(indices),
            **counts,
            "saved_pct": round(100 * (1 - counts["excerpt_tokens"] / counts["top5_tokens"]), 2),
        }

    return {
        "threshold": threshold,
        "calibration": evaluate(train),
        "original": evaluate(original),
        "additional": evaluate(additional),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("features", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.dataset, args.features), indent=2))
