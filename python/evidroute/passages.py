"""Extractive retrieval with source offsets. Keep original text intact."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Span:
    source: int
    start: int
    end: int


def split_passages(passages: list[str]) -> list[Span]:
    """Cut at sentence boundaries, preserving indices into the original Unicode string."""
    spans = []
    for i, text in enumerate(passages):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected nonempty passages")
        start = len(text) - len(text.lstrip())
        for match in re.finditer(r"\s+", text):
            left, right = match.span()
            if left <= start or right == len(text):
                continue
            if "\n" not in match[0]:
                if text[left - 1] not in ".!?" or text[right].islower():
                    continue
                if text[left - 1] == "." and re.search(
                    r"\b(?:\w|St|Dr|Mr|Ms|Mrs|Prof|ThS|TS|TP|Pgs)$",
                    text[max(0, left - 7) : left - 1],
                    re.I,
                ):
                    continue
            spans.append(Span(i, start, left))
            start = right
        spans.append(Span(i, start, len(text.rstrip())))
    return spans


def _terms(text):
    return dict.fromkeys(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


@dataclass(frozen=True, slots=True)
class Ranking:
    scores: tuple[float, ...]
    sentences: tuple[float, ...]
    _index: object | None = field(default=None, repr=False, compare=False)

    def support(self, candidates):
        """Best hybrid score plus half its margin. Calibrate before thresholding."""
        if (
            not 2 <= len(candidates) <= len(self.scores)
            or any(type(i) is not int or not 0 <= i < len(self.scores) for i in candidates)
            or len(set(candidates)) != len(candidates)
        ):
            raise ValueError("expected at least two distinct valid source indices")
        a, b = sorted((self.scores[i] for i in candidates), reverse=True)[:2]
        return a + 0.5 * (a - b)


class PassageIndex:
    """Build once for a fixed corpus. Supply its document and sentence cosines per query."""

    __slots__ = ("_identity", "_passages", "_spans", "_sentences", "_groups", "_postings")

    @property
    def passages(self):
        return self._passages

    @property
    def spans(self):
        return self._spans

    @property
    def sentences(self):
        return self._sentences

    def __init__(self, passages):
        if isinstance(passages, (str, bytes)) or not 1 <= len(passages) <= 4096:
            raise ValueError("expected 1..4096 passages")
        self._identity = object()
        self._passages = tuple(passages)
        self._spans = tuple(split_passages(self.passages))
        self._sentences = tuple(self.passages[x.source][x.start : x.end] for x in self.spans)
        self._postings = {}
        self._groups = [[] for _ in self.passages]
        for k, (item, text) in enumerate(zip(self.spans, self.sentences, strict=True)):
            self._groups[item.source].append(k)
            for term in _terms(text):
                self._postings.setdefault(term, []).append(k)

    def rank(self, query, documents, sentences) -> Ranking:
        if not isinstance(query, str) or not query.strip() or len(query) > 4096:
            raise ValueError("expected a query of 1..4096 characters")
        if len(documents) != len(self.passages) or len(sentences) != len(self.spans):
            raise ValueError("score arrays must align with the index")
        if any(
            not -1.00001 <= float(x) <= 1.00001 for row in (documents, sentences) for x in row
        ):
            raise ValueError("expected finite cosine similarities")
        overlap = [0.0] * len(self.spans)
        total = 0.0
        for term in _terms(query):
            posting = self._postings.get(term, ())
            weight = math.log((1 + len(self.spans)) / (1 + len(posting)))
            total += weight
            for j in posting:
                overlap[j] += weight
        values = tuple(
            0.75 * float(documents[item.source])
            + 0.25 * float(sentences[k])
            + 0.1 * overlap[k] / (total or 1.0)
            for k, item in enumerate(self.spans)
        )
        return Ranking(
            tuple(max(values[k] for k in group) for group in self._groups), values, self._identity
        )

    def extract(self, ranking: Ranking, lengths, *, gap=0.02, full_limit=256) -> tuple[Span, ...]:
        """Keep up to five close sources. Retain a predecessor to resolve references."""
        if (
            ranking._index is not self._identity
            or len(lengths) != len(self.passages)
            or len(ranking.scores) != len(lengths)
            or len(ranking.sentences) != len(self.spans)
        ):
            raise ValueError("index mismatch")
        if (
            not math.isfinite(gap)
            or gap < 0
            or type(full_limit) is not int
            or full_limit < 0
            or any(type(v) is not int or v <= 0 for v in lengths)
        ):
            raise ValueError("invalid gap, full limit or document lengths")
        order = sorted(range(len(lengths)), key=ranking.scores.__getitem__, reverse=True)
        keep = [i for i in order[:5] if ranking.scores[order[0]] - ranking.scores[i] <= gap]
        out = []
        for i in keep:
            group = self._groups[i]
            best = sorted(group, key=ranking.sentences.__getitem__, reverse=True)[:2]
            picked = sorted({j for k in best for j in (max(group[0], k - 1), k)})
            if (len(keep) == 1 and lengths[i] <= full_limit) or len(picked) == len(group):
                out.append(Span(i, 0, len(self.passages[i])))
            else:
                out.extend(self.spans[k] for k in picked)
        return tuple(out)
