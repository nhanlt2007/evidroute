"""Evaluate the installed text policy alone on the original and held-out question pools."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from eval_public import E5, sample
from evidroute import select_pair
from train_pairs import VALIDATION_SIZE

STRICT_ALPHA = 0.025


def evaluate(rows, indices, tokenizer):
    t = []
    counts = dict(
        queries=len(indices),
        strict_hits=0,
        strict_opened=0,
        refused=0,
        opened=0,
        hits=0,
        cited=0,
        full_pairs=0,
        used=0,
        total=0,
    )
    for i in indices:
        q, docs = rows[i]
        lengths = [
            len(tokenizer.encode(d, add_special_tokens=False, verbose=False)) for d in docs
        ]
        for positive in (False, True):
            ids = np.random.default_rng(2027 + i).permutation(
                range(5) if positive else range(2, 7)
            )
            candidates = [docs[k] for k in ids]
            start = time.perf_counter_ns()
            decision = select_pair(q, candidates)
            t.append((time.perf_counter_ns() - start) / 1000)
            selected = {int(ids[j]) for j in decision.indices}
            counts["total"] += sum(lengths[j] for j in ids)
            counts["used"] += sum(lengths[j] for j in selected)
            counts["cited"] += len(selected)
            counts["hits"] += len(selected & {0, 1})
            counts["full_pairs"] += int(selected == {0, 1})
            counts["refused"] += int(not positive and decision.abstain)
            counts["opened"] += int(positive and not decision.abstain)
            # Tightening only the partial cutoff cannot change the winning pair.
            if positive and decision.partial_p_value <= STRICT_ALPHA:
                counts["strict_hits"] += len(selected & {0, 1})
                counts["strict_opened"] += int(not decision.abstain)
    counts["p50_us"], counts["p99_us"] = [
        round(sorted(t)[math.ceil(len(t) * f) - 1], 3) for f in (0.5, 0.99)
    ]
    counts.update(partial_refusals(rows, indices))
    return counts


def partial_refusals(rows, indices):
    """Keep exactly one gold title plus four distractors, once per gold title."""
    refused = strict = 0
    for i in indices:
        question, docs = rows[i]
        for gold in (0, 1):
            ids = np.random.default_rng(2027 + i).permutation([gold, 2, 3, 4, 5])
            decision = select_pair(question, [docs[k] for k in ids])
            refused += int(decision.abstain)
            strict += int(decision.abstain or decision.partial_p_value > STRICT_ALPHA)
    return dict(partial_refusals=refused, strict_refusals=strict)


def remaining(train, extra, used, unseen):
    """Greedily reserve every remaining disjoint pool, shard 1 before shard 0."""
    used = set(used)
    used.update(d.partition("\n")[0] for _, docs in unseen for d in docs)
    last = sample(extra, None, split="extra", exclude=used)
    used.update(d.partition("\n")[0] for _, docs in last for d in docs)
    return last + sample(train, None, split="training", exclude=used)


def run(path, train, extra):
    from transformers import AutoTokenizer

    rows = sample(path, VALIDATION_SIZE)
    tok = AutoTokenizer.from_pretrained(
        "intfloat/multilingual-e5-base",
        revision=E5,
        local_files_only=True,
        trust_remote_code=False,
    )
    select_pair(rows[0][0], rows[0][1][2:])
    out = {
        name: evaluate(rows, idx, tok)
        for name, idx in [
            ("original", range(80, 200)),
            ("validation", range(VALIDATION_SIZE)),
            ("diagnostic_400", range(2580, 2980)),
        ]
    }

    if train is not None and extra is not None:
        used = {doc.partition("\n")[0] for _, docs in rows for doc in docs}
        fitting = sample(train, 12000, split="training", exclude=used)
        used.update(doc.partition("\n")[0] for _, docs in fitting for doc in docs)
        unseen = sample(extra, 6000, split="extra", exclude=used)
        out["independent"] = evaluate(unseen, range(2000), tok)
        final = range(2000, 4000)
        out["post_freeze"] = evaluate(unseen, final, tok)
        out["fresh"] = evaluate(unseen, range(4000, 6000), tok)
        final_rows = remaining(train, extra, used, unseen)
        out["holdout_13"] = evaluate(final_rows, range(len(final_rows)), tok)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--train", type=Path)
    p.add_argument("--extra", type=Path)
    a = p.parse_args()
    if bool(a.train) != bool(a.extra):
        p.error("provide both training and extra shards")
    print(json.dumps(run(a.dataset, a.train, a.extra), indent=2))
