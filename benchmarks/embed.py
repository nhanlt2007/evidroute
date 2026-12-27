"""One-time local preparation. Only derived aggregates enter the repository."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from evidroute.passages import split_passages
from transformers import AutoModel, AutoTokenizer

REV = "d128750597153bb5987e10b1c3493a34e5a4502a"
MODEL = "intfloat/multilingual-e5-base"
DIGEST = "f619a1eb11fb42d3ab0834259e488a65f585447ef6154437bfb7199d85161a04"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.dataset.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expected the pinned XQuAD-vi file")
    docs, queries, articles, extra = [], [], [], []
    for i, article in enumerate(json.loads(raw)["data"]):
        for p in article["paragraphs"]:
            docs.append(p["context"])
            selected = min(p["qas"], key=lambda q: hashlib.sha256(q["id"].encode()).digest())
            queries.append(selected["question"])
            articles.append(i)
            extra.extend(q["question"] for q in p["qas"] if q["id"] != selected["id"])
    assert len(set(docs)) == len(queries) == 240 and len(set(articles)) == 48
    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(
        MODEL, revision=REV, local_files_only=True, trust_remote_code=False
    )
    net = AutoModel.from_pretrained(
        MODEL, revision=REV, local_files_only=True, trust_remote_code=False, use_safetensors=True
    ).eval()

    @torch.inference_mode()
    def encode(texts):
        out = []
        for i in range(0, len(texts), 12):
            batch = tok(
                texts[i : i + 12],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            mask = batch.attention_mask[..., None]
            mean = (net(**batch).last_hidden_state * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(mean, dim=1))
        return torch.cat(out).numpy()

    counts = [len(tok.encode(p, add_special_tokens=False)) for p in docs]
    spans = split_passages(docs)
    texts = [docs[x.source][x.start : x.end] for x in spans]
    print(len(spans), len(extra), flush=True)
    np.savez(
        args.output,
        docs=encode(["passage: " + p for p in docs]),
        queries=encode(["query: " + q for q in queries]),
        articles=articles,
        counts=counts,
        sentences=encode(["passage: " + p for p in texts]),
        positions=[(x.source, x.start, x.end) for x in spans],
        sentence_counts=[len(tok.encode(p, add_special_tokens=False)) for p in texts],
        extra_queries=encode(["query: " + q for q in extra]),
    )


if __name__ == "__main__":
    main()
