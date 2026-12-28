"""Train only the semantic adapter. Input checks run before any model load."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from evidroute.pairs import _model, _predict, features
from evidroute.semantic import BASE, _checked, _forward, _pack, _tokens
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch import nn
from train_pairs import training_rows
from transformers import AutoModelForSequenceClassification


def examples(rows, offset, tokenizer, hard=False):
    model = _model()
    pairs = []
    for i, (question, docs) in enumerate(rows, offset):
        gold = (i + hard) % 2
        # Pass one samples the first distractor in the deterministic digest order.
        # Mine the most plausible wrong peer only on the reverse pass.
        neg = 2
        if hard:
            partial = [docs[gold], *docs[2:6]]
            scores = [_predict(model, row) for row in features(question, partial)[:4]]
            if max(scores) < -4:
                continue
            neg = int(np.argmax(scores)) + 2
        t = _tokens(tokenizer, question, docs)
        for a, b in [(0, 1), (gold, neg)]:
            if docs[b] < docs[a]:
                a, b = b, a
            pairs.append(_pack(t[0], t[1 + a], t[1 + b]))
    return np.array(pairs, dtype=np.int32)


class Adapt(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, 12, bias=False)
        self.up = nn.Linear(12, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + 2 * self.up(self.down(x))


def build(base):
    # Present only the verified bytes to the upstream loader, with no sidecar files.
    with TemporaryDirectory() as staging:
        for name, limit in (("config.json", 16384), ("model.safetensors", 96 << 20)):
            (Path(staging) / name).write_bytes(_checked(base / name, BASE[name], limit))
        m = AutoModelForSequenceClassification.from_pretrained(
            staging,
            revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        )
    m.requires_grad_(False)
    for layer in m.bert.encoder.layer:
        a = layer.attention.self
        a.query = Adapt(a.query)
        a.value = Adapt(a.value)
        layer.attention.output.dense = Adapt(layer.attention.output.dense)
        layer.output.dense = Adapt(layer.output.dense)
    m.classifier = nn.Linear(384, 1)
    return m


def fit(base, rows, tokenizer, previous=None):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    m = build(base).to("mps").train()
    ps = {n: p for n, p in m.named_parameters() if p.requires_grad}
    if previous is not None:
        with torch.no_grad():
            for name, w in previous.items():
                ps[name].copy_(w)
    optim = torch.optim.AdamW(ps.values(), lr=0.0005, weight_decay=0.01)
    rng = np.random.default_rng(42)
    step = 0

    hard = previous is not None
    chunk = len(rows) if hard else 4096
    for k in range(0, len(rows), chunk):
        data = examples(rows[k : k + chunk], k, tokenizer, hard)
        if hard and len(data) != 27010:
            raise ValueError("unexpected hard-negative count")
        ids = rng.permutation(len(data) // 2)
        for j in range(0, len(ids), 48):
            idx = (ids[j : j + 48, None] * 2 + np.arange(2)).ravel()
            x = torch.tensor(data[idx], device="mps", dtype=torch.long)
            optim.zero_grad(set_to_none=True)
            optim.param_groups[0]["lr"] = (
                0.00045 * min(1, (step + 1) / 60) * max(0.12, 1 - step / 1000)
            )
            if hard:
                optim.param_groups[0]["lr"] = (
                    0.0002 * min(1, (step + 1) / 20) * max(0.1, 1 - step / (len(data) / 96))
                )
            with torch.autocast("mps", dtype=torch.float16):
                logits = _forward(m, x)
                y = logits.view(-1, 2)
                loss = (
                    nn.functional.softplus(-y[:, 0]) + nn.functional.softplus(y[:, 1])
                ).mean() / 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(ps.values()), 1.0)
            optim.step()
            if step % 25 == 0:
                print(step, float(loss.detach().item()), flush=True)
                if not torch.isfinite(loss):
                    raise ValueError("unstable")
            step += 1
    return {n: p.detach().cpu().contiguous() for n, p in ps.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("validation", "train", "extra", "base", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_buffer(
        _checked(args.base / "tokenizer.json", BASE["tokenizer.json"], 1 << 20)
    )
    base, extended = training_rows(args.validation, args.train, args.extra)
    rows = base[1000:] + extended

    initial = fit(args.base, rows, tokenizer)
    final = fit(args.base, rows, tokenizer, initial)
    save_file(final, str(args.output))
