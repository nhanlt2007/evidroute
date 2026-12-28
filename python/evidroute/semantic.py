"""Optional local semantic verification of the two highest-scoring pairs."""

import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

from .pairs import STOP, _model, _predict, _snapshot, features, words

_VOCAB_SHA256 = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
BASE = {
    "config.json": "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
    "model.safetensors": "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
    "tokenizer.json": _VOCAB_SHA256,
}
ADAPTER = "fcb928c5502fe495ecda17f421120df4c706ab782c9d39b024b40e538befe794"
PAIRS = tuple(itertools.combinations(range(5), 2))


def _checked(path, expected, limit):
    with Path(path).open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected file content for {Path(path).name}")
    return data


def _load(base, adapter, device):
    import torch
    from safetensors.torch import load
    from tokenizers import Tokenizer
    from transformers import BertConfig, BertForSequenceClassification

    def read(name, limit):
        return _checked(Path(base) / name, BASE[name], limit)

    cfg = BertConfig.from_dict(json.loads(read("config.json", 16384)))
    tokenizer = Tokenizer.from_buffer(read("tokenizer.json", 1 << 20))
    state = load(read("model.safetensors", 96 << 20))
    state.pop("bert.embeddings.position_ids", None)
    weights = load(_checked(adapter, ADAPTER, 4 << 20))
    # Fold low-rank updates into the frozen model once at load time.
    for name in list(weights):
        if name.endswith(".down.weight"):
            key = name.removesuffix(".down.weight")
            state[key + ".weight"].add_(2 * weights.pop(key + ".up.weight") @ weights.pop(name))
    if set(weights) != {"classifier.weight", "classifier.bias"}:
        raise ValueError("unexpected adapter keys")
    state.update(weights)
    with torch.random.fork_rng(devices=[]):
        model = BertForSequenceClassification(cfg)
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval().to(device), tokenizer


def _pack(q, left, right, *, length=256, question_limit=48):
    q = q[:question_limit]
    n = (length - 4 - len(q)) // 2
    ids = [101, *q, 102, *left[:n], 102, *right[:n], 102]
    return ids + [0] * (length - len(ids))


def _tokens(tokenizer, q, docs):
    encoded = tokenizer.encode_batch(
        [q] + [s.replace("\n", " : ", 1) for s in docs], add_special_tokens=False
    )
    return [t.ids for t in encoded]


def _forward(model, x):
    mask = x.ne(0)
    boundaries = x.eq(102).int()
    types = (boundaries.cumsum(dim=1) - boundaries).clamp(max=1).long()
    return model(input_ids=x, attention_mask=mask, token_type_ids=types).logits.view(-1).float()


def _shortlist(question, docs):
    if type(question) is not str or not question.strip() or len(question) > 4096:
        raise ValueError("invalid question")
    tree = _model()
    scores = [_predict(tree, row) for row in features(question, docs)]
    terms = set(words(question)) - STOP
    options = []
    for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:2]:
        a, b = PAIRS[i]
        if scores[i] <= -6 or scores.count(scores[i]) != 1:
            continue
        if terms.isdisjoint(words(docs[a])) and terms.isdisjoint(words(docs[b])):
            continue
        options.append((scores[i], (a, b)))
    return options


WEIGHT = 0.6
DEFAULT = 0.35
STRICT = 2.5


@dataclass(frozen=True, slots=True)
class SemanticDecision:
    """A ranking margin is not a probability or a conformal p-value."""

    indices: tuple[int, ...]
    score: float | None

    @property
    def abstain(self):
        return not self.indices


def _decide(scores, threshold):
    if not scores or not all(math.isfinite(s) for s, _ in scores):
        return SemanticDecision((), None)
    best = max(s for s, _ in scores)
    winners = [ids for s, ids in scores if s == best]
    return SemanticDecision(winners[0] if len(winners) == 1 and best > threshold else (), best)


def _prepare(question, candidates, tokenizer):
    docs = _snapshot(candidates)
    options = _shortlist(question, docs)
    if not options:
        return []
    q, *tokens = _tokens(tokenizer, question, docs)
    # A literal control token could otherwise create a fake segment boundary.
    if any(k in (0, 101, 102) for seq in (q, *tokens) for k in seq):
        return []
    rows = []
    for raw, indices in options:
        a, b = sorted(indices, key=docs.__getitem__)
        rows.append((raw, indices, _pack(q, tokens[a], tokens[b])))
    return rows


class SemanticSelector:
    """Check a pair using a pinned local MiniLM model and a trained adapter."""

    def __init__(self, base_dir, adapter, *, device="cpu"):
        if device not in ("cpu", "cuda", "mps"):
            raise ValueError("expected cpu, cuda or mps")
        self._device = device
        self._model, self._tokenizer = _load(base_dir, adapter, device)

    def _scores(self, groups):
        rows = [row for group in groups for _, _, row in group]
        if len(rows) > 128:
            raise ValueError("too many pairs")
        if not rows:
            return [[] for _ in groups]
        import torch

        x = torch.tensor(rows, device=self._device, dtype=torch.long)
        with (
            torch.inference_mode(),
            torch.autocast(self._device, dtype=torch.float16, enabled=self._device == "mps"),
        ):
            values = iter(_forward(self._model, x).cpu().tolist())
        return [
            [(raw + WEIGHT * next(values), indices) for raw, indices, _ in group]
            for group in groups
        ]

    def select_pair(self, question, candidates, *, strict=False):
        """Select two original indices or abstain. Retain no text or source identifiers."""
        if type(strict) is not bool:
            raise ValueError("strict must be a bool")
        group = _prepare(question, candidates, self._tokenizer)
        return _decide(self._scores([group])[0], STRICT if strict else DEFAULT)
