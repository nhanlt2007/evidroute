"""Symmetric two-source features for English title + passage candidates."""

import itertools
import json
import math
import re
import unicodedata
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def words(s):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKD", s).casefold())


STOP = set(
    "are is a an does do was were in on as the and there to he she with his her its their that this which what who whom by from at of if how when than for did it where has had have or both same be whose also name year country during under".split()
)


def grams(ws):
    return set(zip(ws, ws[1:], strict=False))


def ratio(a, b):
    return len(a & b) / (len(a) or 1)


def prep(s):
    w = words(s)
    return (set(w) - STOP, grams(w), " " + " ".join(w) + " ")


def features(question, docs):
    """One row per unordered pair. No corpus IDs, labels or source positions enter a row."""
    query, query_grams, query_text = prep(question)
    names = {terms.casefold() for terms in re.findall(r"\b[A-Z0-9]\w*", question)} - STOP

    def process(d):
        heading, _, body = d.partition("\n")
        title, title_grams, title_text = prep(heading.partition(" (")[0])
        terms, bigrams, text = prep(d)
        cap = {m.casefold() for m in re.findall(r"\b[A-Z0-9]\w*", body)} - STOP
        return title, title_grams, title_text, terms, bigrams, text, cap

    chunks = list(map(process, docs))
    counts = Counter(term for c in chunks for term in c[3])

    def weighted(items):
        return sum(6 - counts[term] for term in items)

    def idf_ratio(a, other):
        return weighted(a & other) / (weighted(a) or 1)

    # Directional title, name, unigram, bigram and cross-document bridge evidence.
    def pair(a, b2):
        title, title_grams, title_text, terms, bigrams, text, caps = a
        (
            other_title,
            other_title_grams,
            other_title_text,
            other_terms,
            other_bigrams,
            other_text,
            other_caps,
        ) = b2
        return [
            float(title_text in query_text),
            float(title_text in other_text),
            float(title_text in query_text or title_text in other_text),
            len(title),
            len(query & title),
            ratio(title, query),
            ratio(title, other_terms),
            ratio(title, other_terms | query),
            ratio(title_grams, query_grams | other_bigrams),
            len(query & terms),
            ratio(query, terms),
            len(query & terms - other_terms),
            len(terms & other_terms - query),
            len(query_grams & bigrams),
            len((terms & names) - other_terms),
            len(terms & query - other_title - title),
            len(other_bigrams & bigrams - query_grams),
            len(names & title),
            ratio(title, names),
            len(terms & other_terms & names),
            len(title & other_caps),
            ratio(title, other_caps),
            len(caps & query),
            len(caps & names),
            len((title & other_caps) - query),
            len((title & names) - other_terms),
            len((title & query) - other_title),
            len(title - (other_terms | query)),
            weighted(title & other_terms),
            weighted(title & query),
            weighted(terms & query),
            weighted((terms & query) - other_terms),
            idf_ratio(title, query | other_terms),
            ratio(title, other_caps | names),
            len(terms),
            len(caps),
            len(bigrams & query_grams - other_bigrams),
            len((terms & names) - title),
            len((title & other_terms) - other_title),
            len((terms & query) - title),
        ]

    result = []
    for a, c in itertools.combinations(chunks, 2):
        title, title_grams, title_text, terms, bigrams, text, caps = a
        (
            other_title,
            other_title_grams,
            other_title_text,
            other_terms,
            other_bigrams,
            other_text,
            other_caps,
        ) = c
        union = terms | other_terms
        titles = title | other_title
        # Pool coverage and term rarity, then min/max to remove orientation.
        row = [
            len(query),
            len(query - union),
            ratio(query, union),
            ratio(query_grams, bigrams | other_bigrams),
            len(query_grams - (bigrams | other_bigrams)),
            len((query_grams & bigrams) | (query_grams & other_bigrams)),
            len(query & titles),
            ratio(titles, query),
            ratio(query, titles),
            len(names - union),
            ratio(names, union),
            ratio(names, titles),
            len((terms & other_terms) - title - other_title),
            len((bigrams & other_bigrams) - title_grams - other_title_grams),
            len((terms & other_terms) & query),
            ratio(terms | other_terms, terms & other_terms),
            len((query_grams & title_grams) | (query_grams & other_title_grams)),
            math.fsum(1 / counts[k] for k in union & query),
            weighted(union & query),
            weighted(names & union),
            weighted(names & titles),
            weighted(titles & query),
            weighted(query - union),
            idf_ratio(query, union),
            idf_ratio(query, titles),
            len((query & union) - titles),
            len((caps | other_caps) & names),
            len((caps & other_caps) - query),
            len((caps & other_caps) & query),
            len((caps & other_caps) - titles),
            weighted((caps & other_caps) - titles),
            weighted((terms & other_terms) - query),
            len(terms | other_terms),
            len((union & query) - STOP),
            len(query & terms & other_terms),
            ratio(names, caps | other_caps),
            ratio(titles, names | caps | other_caps),
        ]
        for m, n in zip(pair(a, c), pair(c, a), strict=True):
            row.extend((min(m, n), max(m, n)))
        result.append(row)
    return result


@dataclass(frozen=True, slots=True)
class PairDecision:
    indices: tuple[int, ...]
    p_value: float

    @property
    def abstain(self):
        return not self.indices


@lru_cache(maxsize=1)
def _model():
    # Read only the packaged numeric model. Never unpickle user-supplied objects.
    return json.loads(Path(__file__).with_name("pair_model.json").read_text(encoding="utf8"))


def _predict(model, row):
    score = model["base"]
    for tree in model["trees"]:
        node = tree[0]
        while len(node) > 1:
            column, cutoff, left, right = node
            node = tree[left if row[column] <= cutoff else right]
        score += node[0]
    return score


def select_pair(question: str, candidates: list[str], *, alpha: float = 0.015) -> PairDecision:
    """Choose two of five distinct authorized English notes, each 'title\\nbody'.

    Use only for two-hop selection. Calibrated on HotpotQA missing-title pools.
    No provider calls, model downloads, source IDs or external predictions required.
    """
    if not isinstance(question, str) or not question.strip() or len(question) > 4096:
        raise ValueError("expected a nonempty question up to 4096 characters")
    if type(alpha) not in (int, float) or not 0 < alpha < 1:
        raise ValueError("expected 0 < alpha < 1")
    if not isinstance(candidates, (list, tuple)) or len(candidates) != 5:
        raise ValueError("expected five titled notes")
    titles = set()
    for d in candidates:
        if not isinstance(d, str) or len(d) > 16384:
            raise ValueError("invalid note")
        title, _, body = d.partition("\n")
        key = unicodedata.normalize("NFC", title.strip())
        if not key or not body.strip() or key in titles:
            raise ValueError("expected distinct titles and nonempty bodies")
        titles.add(key)
    model = _model()
    scores = [_predict(model, row) for row in features(question, candidates)]
    best = max(scores)
    null = model["null"]
    p = (1 + len(null) - bisect_left(null, best)) / (1 + len(null))
    if p > alpha or scores.count(best) != 1:
        return PairDecision((), p)
    indices = tuple(itertools.combinations(range(5), 2))[scores.index(best)]
    # The passages can strongly support each other while ignoring the query.
    terms = set(words(question)) - STOP
    if all(terms.isdisjoint(words(candidates[i])) for i in indices):
        return PairDecision((), p)
    return PairDecision(indices, p)
