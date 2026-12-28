"""Pinned HotpotQA validation subset. No downloads, no model-supplied Python."""

import hashlib
import time
from pathlib import Path

import numpy as np

DATA = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
E5 = "d128750597153bb5987e10b1c3493a34e5a4502a"
BGE = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
CAL = 80
TEST = 120


def digest(value):
    return hashlib.sha256(value.encode()).digest()


TRAIN_DATA = "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68"


EXTRA_DATA = "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f"


def _ordered(path, split):
    import pyarrow.parquet as pq

    limit = 200_000_000 if split != "validation" else 40_000_000
    digest_expected = {"validation": DATA, "training": TRAIN_DATA, "extra": EXTRA_DATA}[split]
    if (
        path.stat().st_size > limit
        or hashlib.sha256(path.read_bytes()).hexdigest() != digest_expected
    ):
        raise ValueError("expected the pinned HotpotQA distractor split")
    table = pq.read_table(path, columns=["id", "question", "supporting_facts", "context"])
    order = sorted(range(len(table)), key=lambda i: digest(table["id"][i].as_py()))
    for i in order:
        r = table.slice(i, 1).to_pylist()[0]
        context = r["context"]
        titles = context["title"]
        gold = set(r["supporting_facts"]["title"])
        if len(gold) != 2 or len(titles) != len(set(titles)) or not gold.issubset(titles):
            continue
        indices = sorted(range(len(titles)), key=lambda k: digest(r["id"] + titles[k]))
        good = [k for k in indices if titles[k] in gold]
        bad = [k for k in indices if titles[k] not in gold]
        yield r["question"], context, good, bad


def sample(path, count=CAL + TEST, *, split="validation", exclude=(), skip_questions=None):
    """The expansion split can reuse training titles, never evaluation titles."""
    seen = set(exclude)
    rows = []
    for question, context, good, bad in _ordered(path, split):
        titles = context["title"]
        if skip_questions is not None:
            if question in skip_questions:
                continue
            bad = [k for k in bad if titles[k] not in seen]
        bad = bad[:5]
        chosen = good + bad
        if len(bad) != 5 or any(titles[k] in seen for k in chosen):
            continue
        if skip_questions is None:
            seen.update(titles[k] for k in chosen)
        else:
            skip_questions.add(question)
        docs = [titles[k] + "\n" + " ".join(context["sentences"][k]) for k in chosen]
        rows.append((question, docs))
        if len(rows) == count:
            return rows
    if count is None:
        return rows
    raise ValueError("too few disjoint cases")


def public(path: Path, device: str):
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    rows = sample(path)
    torch.set_num_threads(4)
    ename = "intfloat/multilingual-e5-base"
    bname = "BAAI/bge-reranker-v2-m3"
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(ename, revision=E5, **opts)
    encoder = (
        AutoModel.from_pretrained(ename, revision=E5, use_safetensors=True, **opts)
        .eval()
        .to(device)
    )

    @torch.inference_mode()
    def embed(texts, encoder=encoder):
        parts = []
        for offset in range(0, len(texts), 16):
            inputs = tok(
                texts[offset : offset + 16],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(device)
            mask = inputs.attention_mask[..., None]
            pooled = (encoder(**inputs).last_hidden_state * mask).sum(1) / mask.sum(1)
            parts.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
        return np.concatenate(parts).astype(np.float64)

    q = embed(["query: " + question for question, _ in rows])
    docs = [s for _, notes in rows for s in notes]
    v = embed(["passage: " + s for s in docs]).reshape(len(rows), 7, -1)
    lengths = np.array(
        [len(tok.encode(s, add_special_tokens=False, verbose=False)) for s in docs]
    ).reshape(len(rows), 7)
    del encoder, embed
    tokenizer = AutoTokenizer.from_pretrained(bname, revision=BGE, **opts)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            bname, revision=BGE, use_safetensors=True, **opts
        )
        .eval()
        .to(device)
    )

    @torch.inference_mode()
    def rerank(i, indices):
        question, notes = rows[i]
        inputs = tokenizer(
            [question] * len(indices),
            [notes[k] for k in indices],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)
        scores = model(**inputs).logits.flatten().float().cpu().numpy()
        if not np.isfinite(scores).all() or scores.shape != (5,):
            raise ValueError("invalid reranker output")
        return scores

    rerank(0, list(range(5)))
    cases = []
    for i in range(len(rows)):
        for positive in [False] if i < CAL else [False, True]:
            # Gold positions are hidden by a reproducible permutation.
            idx = np.random.default_rng(2027 + i).permutation(
                range(5) if positive else range(2, 7)
            )
            gold = {p for p, k in enumerate(idx) if k < 2}
            start = time.perf_counter_ns()
            logits = rerank(i, idx)
            elapsed = (time.perf_counter_ns() - start) / 1000
            cases.append((q[i], v[i, idx], lengths[i, idx], gold, logits, elapsed))
        if (i + 1) % 20 == 0:
            print(f"HotpotQA {i + 1}/{len(rows)}", flush=True)
    return cases


if __name__ == "__main__":
    from run_benchmarks import main

    main()
