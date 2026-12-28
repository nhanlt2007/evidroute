"""Symmetric two-source features for English title + passage candidates."""

import hashlib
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
    for row, links in zip(result, _links(question, docs), strict=True):
        row.extend(links)
    for row, contrast in zip(result, _contrast(question, docs), strict=True):
        row.extend(contrast)
    for row, support in zip(result, _sentence_support(question, docs), strict=True):
        row.extend(support)
    return result


def _sentence_support(question, docs):
    """Score whether one sentence connects the question to the peer title.

    Also measure how often competing notes cover the same phrases. No
    collection statistics, retrieval order or previous questions enter here.
    """
    q = words(question)

    def grams(seq):
        return {
            tuple(seq[i : i + n])
            for n in (1, 2, 3)
            for i in range(len(seq) - n + 1)
            if any(k not in STOP for k in seq[i : i + n])
        }

    qg = grams(q)

    def tokens(s):
        return {k[:6] for k in words(s) if k not in STOP and len(k) > 1}

    content = tokens(question)

    def parse(d):
        h, b = d.split("\n", 1)
        title = h.split(" (")[0]
        wt = words(title)
        wb = words(b)
        ts = tokens(title)
        full = tokens(h)
        sent = [tokens(s) for s in re.split(r"[.?!]\s+", b) if s.strip()]
        sent = sent or [set()]
        parts = set.union(*sent)
        bg = grams(wb)
        tg = grams(wt)
        names = {s for s in re.findall(r"\b[A-Z0-9]\w*", b) if s.lower() not in STOP}
        hits = [len(s & content) for s in sent]
        norm = math.sqrt(1 + len(wb))
        return (
            ts,
            parts,
            sent,
            tg,
            bg,
            full,
            names,
            [
                len(wb),
                len(sent),
                len(qg & bg) / norm,
                len(qg & tg),
                len((qg & bg) - tg) / norm,
                len(content & parts) / norm,
                len(ts - content),
                len(names) / norm,
                len(parts) / norm,
                max(hits),
                sum(hits),
                sum(v > 0 for v in hits),
                len(full - ts - content),
            ],
        )

    notes = [parse(d) for d in docs]

    # The two directions model opposite orders of the reasoning chain.
    def directed(a, b):
        title, body, sentences, title_phrases, body_phrases, full, _, _ = a
        peer_title, peer_body, _, peer_title_phrases, peer_phrases, _, _, _ = b
        return [
            len((body & peer_title) - title),
            len(body & peer_title) / max(1, len(peer_title)),
            len(peer_title - body),
            len(peer_title - body - content),
            len((full - title) - content - peer_body),
            len((full - title) & (content | peer_body)),
            len((title_phrases & peer_phrases) - qg),
            len((title_phrases & qg) - peer_phrases),
            len((qg & body_phrases) - peer_phrases - title_phrases),
            len((qg & body_phrases) - peer_phrases - peer_title_phrases - title_phrases),
            len((content & body) - title - peer_title - peer_body),
            len((content & body) - title - peer_body),
            max(len(s & peer_title) for s in sentences),
            max(len(s & content - title - peer_body) for s in sentences),
            max([len(s & content) for s in sentences if s & peer_title] + [0]),
            max(
                [len(s & content - title - peer_title) for s in sentences if s & peer_title] + [0]
            ),
            max([len(s & content - peer_body) for s in sentences if s & peer_title] + [0]),
            max([len(s & peer_body - content - title) for s in sentences if s & content] + [0]),
            max([len(s & (content | peer_title)) for s in sentences]),
            len(set.union(*(s for s in sentences if s & content), set()) & peer_title),
            len((body & peer_title) - content),
            len(content & title - peer_body),
            len(body - peer_body - content),
        ]

    out = []
    for i, j in itertools.combinations(range(5), 2):
        a, b = notes[i], notes[j]
        rest = [note for idx, note in enumerate(notes) if idx not in (i, j)]
        heads = set.union(*(note[0] for note in rest))
        allterms = set.union(*(note[1] for note in rest))
        common = set.intersection(*(note[1] for note in rest))
        altgrams = set.union(*(note[4] for note in rest))
        title, body, sentences, title_grams, body_grams, full_title, names, _ = a
        (
            peer_title,
            peer_body,
            peer_sentences,
            peer_grams,
            peer_body_grams,
            peer_full_title,
            peer_names,
            _,
        ) = b
        cross = (title & peer_body) | (peer_title & body)
        peer_unique = (peer_body & content) - body
        unique = (body & content) - peer_body
        scores = [
            len((body | peer_body) & content - common),
            len(common & content),
            len(common - content),
            *sorted((len(common & title), len(common & peer_title))),
            len(content & heads - (body | peer_body)),
            len(content & allterms - title - peer_title),
            len(cross - common),
            len((body & peer_body) - content - allterms),
            len((body & peer_body) - content - title - peer_title - allterms),
            len((names & peer_names) - set.union(*(w[6] for w in rest))),
            len((body_grams & peer_body_grams) - qg - altgrams),
            len((body_grams & peer_body_grams) - qg - altgrams - title_grams - peer_grams),
            len((body_grams | peer_body_grams) & qg - altgrams),
            len(qg & altgrams - (body_grams | peer_body_grams)),
            len(qg & altgrams - (title_grams | peer_grams)),
            len(qg & altgrams),
            len((body_grams & peer_body_grams) & qg - altgrams),
            len((title_grams | peer_grams) & qg - altgrams),
            len(
                (full_title | peer_full_title) - (title | peer_title | content | body | peer_body)
            ),
            len((body | peer_body) & content - allterms - title - peer_title),
            len(unique | peer_unique),
            min(len(unique), len(peer_unique)),
            max(len(unique), len(peer_unique)),
            len(
                set.union(*(w for w in sentences if w & unique), set())
                & set.union(*(w for w in peer_sentences if w & peer_unique), set()) - content
            ),
        ]

        for c, d in zip(directed(a, b), directed(b, a), strict=True):
            scores.extend((min(c, d), max(c, d)))
        for c, d, *alt in zip(a[-1], b[-1], *(w[-1] for w in rest), strict=True):
            scores.extend(
                (
                    min(c, d),
                    max(c, d),
                    min(c, d) - max(alt),
                    max(c, d) - min(alt),
                    max(alt) - min(alt),
                    math.fsum(alt),
                )
            )
        out.append(scores)
    return out


def _prefixes(s):
    return [k[:5] for k in words(s) if k not in STOP and len(k) > 1]


def _contrast(question, docs):
    """Compare lead and body coverage against the three alternative documents."""
    tokens = _prefixes(question)
    query = set(tokens)
    upper = {w[:5].lower() for w in re.findall(r"\b[A-Z0-9]\w+", question)} & query
    plain = query - upper

    def parse(doc):
        title, body = doc.split("\n", 1)
        head = set(_prefixes(title.split(" (", 1)[0]))
        lead, *rest = re.split(r"[.?!]\s+", body, maxsplit=1)
        lead = set(_prefixes(lead))
        tail = set(_prefixes(rest[0])) if rest else set()
        counts = Counter(_prefixes(body))
        terms = set(counts)
        nums = {word for word in terms if word.isdecimal()}
        entity = {w[:5].lower() for w in re.findall(r"\b[A-Z0-9]\w+", body)} & terms
        return head, terms, lead, tail, counts, entity, nums

    notes = [parse(d) for d in docs]

    def stats(i, j):
        title, body, lead, tail, counts, entities, numbers = notes[i]
        peer_title, peer_body, peer_lead, peer_tail, _, peer_entities, peer_numbers = notes[j]
        novel = (body - peer_body) & query
        return [
            len(query & body),
            len(query & lead),
            len(query & tail),
            len(query & tail - lead),
            len(query & tail - lead - peer_body),
            len(tail & peer_title - lead),
            len(tail & peer_title - lead - query),
            len(lead & peer_title),
            len(tail & query - peer_body),
            len(tail & entities - query),
            len(query & numbers),
            len(numbers - peer_numbers - query),
            len(numbers - lead),
            len(numbers - tail),
            len((peer_entities & entities) - query),
            len(entities & peer_title),
            len((title - peer_title) & peer_body),
            len((title & peer_body) - query),
            len(title - peer_body - query),
            len(title & query - peer_body),
            len(title & query - peer_title - peer_body),
            len(lead & novel),
            len(upper & novel),
            len(novel - plain - title),
            len(novel - title),
            len(plain & novel),
            len((plain & novel) - lead),
            len(lead & body & query - title),
            len(title & peer_lead),
            len(title & peer_tail),
            len(lead & peer_lead),
            len(tail & peer_lead - query),
            len(body & peer_body - query),
            len(body & upper),
            len(lead & upper),
            len(tail & upper - lead),
            len(tail & plain - lead),
            sum(counts[w] for w in query),
            sum(counts[w] for w in novel),
            sum(counts[w] for w in peer_title),
            sum(counts[w] for w in title),
            len(body),
            len(numbers),
            len(lead),
            len(tail),
        ]

    def solo(note):
        title, terms, lead, tail, counts, entities, numbers = note
        return [
            len(terms & query),
            len(upper & terms),
            len(terms & plain),
            len(query & lead),
            len(query & tail - lead),
            len(title & query),
            len(title - query),
            len(upper & title),
            len(query & entities),
            len(terms),
            len(query & terms) / (len(terms) + 1) ** 0.5,
            sum(counts[w] for w in query) / (sum(counts.values()) + 1) ** 0.5,
        ]

    single = [solo(note) for note in notes]
    result = []
    for i, j in itertools.combinations(range(5), 2):
        title, body, lead, tail, _, entities, numbers = notes[i]
        peer_title, peer_body, peer_lead, peer_tail, _, peer_entities, peer_numbers = notes[j]
        others = [k for k in range(5) if k not in (i, j)]
        rest = set().union(*(notes[k][1] for k in others))
        union = body | peer_body
        row = [
            len(upper - union),
            len(plain - union),
            len(query - union),
            len(query & union - rest),
            len(query & rest - union),
            len(upper & rest - union),
            len(query - rest),
            len(query & (lead | peer_lead)),
            len(query - (tail | peer_tail)),
            len(query - (entities | peer_entities)),
            len(query - (title | peer_title)),
            len((body & peer_body) - rest),
            len((entities & peer_entities) - rest),
            len((entities & peer_entities) - query - rest),
            len(((title & peer_body) | (peer_title & body)) - rest),
            len((numbers & peer_numbers) - query),
            len(numbers | peer_numbers),
            len((entities & peer_entities) - query - title - peer_title),
            len((body & peer_body) - rest - query),
            len((body & peer_body) - query - title - peer_title),
            len((body & peer_body) & plain),
        ]
        for u, v in zip(stats(i, j), stats(j, i), strict=True):
            row.extend((min(u, v), max(u, v)))
        # Contrast the weaker and stronger document with the competing pool.
        for col in zip(single[i], single[j], *(single[k] for k in others), strict=True):
            u, v, *alternatives = col
            row.extend(
                (
                    min(u, v) - max(alternatives),
                    max(u, v) - max(alternatives),
                    min(alternatives),
                    max(alternatives),
                    u + v - math.fsum(alternatives) * 2 / 3,
                )
            )
        result.append(row)
    return result


def _spans(seq, n):
    return set(zip(*(seq[i:] for i in range(n)), strict=False))


def _links(question, docs):
    """Measure cross-title references, names and shared phrases in both directions."""
    tokens = words(question)
    query_terms = set(tokens) - STOP
    names = set(re.findall(r"\b[A-Z0-9]\w*", question))
    query_names = {k for k in names if k.casefold() not in STOP}
    query = " " + " ".join(tokens) + " "

    def parse(d):
        title, body = d.split("\n", 1)
        short = title.partition(" (")[0]
        phrase = " " + " ".join(words(short)) + " "
        terms = words(body)
        lead = terms[:22]
        text = " " + " ".join(terms) + " "
        capitalized = set(re.findall(r"\b[A-Z0-9]\w*", body))
        chunks = [
            k
            for k in re.findall(r"\b(?:[A-Z]\w+)(?: (?:[A-Z]\w+|of|the|and))*", body)
            if k.casefold() not in STOP
        ]
        return (
            short,
            phrase,
            set(words(short)) - STOP,
            terms,
            set(terms) - STOP,
            lead,
            text,
            capitalized,
            chunks,
        )

    notes = list(map(parse, docs))
    freq = Counter(term for item in notes for term in item[4])
    out = []
    overlap = []
    for field, seq, widths in ((3, tokens, (2, 3, 5)), (6, query, (4, 9))):
        for n in widths:
            pieces = _spans(seq, n)
            overlap.append((pieces, {id(a): _spans(a[field], n) & pieces for a in notes}))

    def direction(left, right):
        short, phrase, title, terms, body_terms, lead, text, capitalized, chunks = left
        _, anchor, other, _, other_terms, _, other_text, other_names, _ = right
        common = query_terms & body_terms
        novel = common - other_terms
        first = text.find(anchor)
        exact = phrase in query
        return [
            len(terms),
            len(body_terms) / max(1, len(terms)),
            len(chunks),
            len(short),
            len(title),
            len(capitalized),
            len(body_terms & other),
            ratio(body_terms | other_terms, body_terms & other_terms),
            len(body_terms & query_terms & other_terms),
            len(common),
            len(novel),
            len(novel - title),
            len(capitalized & query_names),
            len((capitalized & query_names) - other_names),
            len(capitalized & other_names),
            len(capitalized & other_names - query_names),
            ratio(query_terms, set(lead)),
            len(query_terms & set(lead) - other_terms),
            len(body_terms & query_terms - title - other),
            len(body_terms & query_terms - title - other - other_terms),
            int(exact),
            int(phrase in other_text),
            int(anchor in text),
            int(exact and anchor in text),
            int(short in question),
            int(short.casefold() in other_text),
            first,
            first / len(text),
            int(phrase in text),
            int(text.startswith(phrase)),
            int(phrase in " " + " ".join(lead) + " "),
            int(title == other),
            int(title <= other),
            len(title & other),
            ratio(title, other_terms),
            ratio(title, query_terms | other_terms),
            ratio(title, other_terms - query_terms),
            ratio(title, {k.casefold() for k in other_names}),
            len(title - query_terms - other_terms),
            len(title & query_terms - other_terms),
            len(title & other_terms - query_terms),
            sum(1 for word in novel if freq[word] == 1),
            sum(1 for word in common if freq[word] >= 3),
            len((body_terms & query_terms) - set(lead)),
            len((body_terms & query_terms) - set(lead) - other_terms),
            len(capitalized - {k for k in capitalized if k.casefold() in title}),
            int("both" in tokens or "or" in tokens),
            int("which" in tokens),
            int("who" in tokens),
        ]

    for a, b in itertools.combinations(notes, 2):
        row = []
        for i, j in zip(direction(a, b), direction(b, a), strict=True):
            row.extend((min(i, j), max(i, j)))
        for pieces, hits in overlap:
            x, y = hits[id(a)], hits[id(b)]
            row.extend(
                [
                    len(pieces - x - y),
                    ratio(pieces, x | y),
                    len(x & y),
                    min(len(x), len(y)),
                    max(len(x), len(y)),
                ]
            )
        out.append(row)
    return out


@dataclass(frozen=True, slots=True)
class PairDecision:
    indices: tuple[int, ...]
    p_value: float
    partial_p_value: float = 1.0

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


def select_pair(
    question: str, candidates: list[str], *, alpha: float = 0.015, partial_alpha: float = 0.072
) -> PairDecision:
    """Choose two of five distinct authorized English notes, each 'title\\nbody'.

    Use only for two-hop selection. Calibrated on HotpotQA missing-title pools.
    No provider calls, model downloads, source IDs or external predictions required.
    """
    if type(question) is not str or len(question) > 4096 or not question.strip():
        raise ValueError("expected a nonempty question up to 4096 characters")
    if type(alpha) not in (int, float) or not 0 < alpha < 1:
        raise ValueError("expected 0 < alpha < 1")
    if type(partial_alpha) not in (int, float) or not 0 < partial_alpha < 1:
        raise ValueError("expected 0 < partial_alpha < 1")
    candidates = _snapshot(candidates)
    model = _model()
    scores = [_predict(model, row) for row in features(question, candidates)]
    best = max(scores)

    def tail(null):
        return (1 + len(null) - bisect_left(null, best)) / (1 + len(null))

    p = tail(model["null"])
    partial = tail(model["partial"])
    if p > alpha or partial > partial_alpha or scores.count(best) != 1:
        return PairDecision((), p, partial)
    indices = tuple(itertools.combinations(range(5), 2))[scores.index(best)]
    terms = set(words(question)) - STOP
    if all(terms.isdisjoint(words(candidates[i])) for i in indices):
        return PairDecision((), p, partial)
    return PairDecision(indices, p, partial)


def _snapshot(candidates, *, resolving=False):
    if type(candidates) not in (list, tuple) or len(candidates) > 5:
        raise ValueError("expected five titled notes")
    candidates = tuple(candidates)
    if len(candidates) > 5 or (not resolving and len(candidates) != 5):
        raise ValueError("expected five titled notes")
    titles = set()
    for d in candidates:
        if type(d) is not str or len(d) > 16384:
            raise ValueError("invalid note")
        title, _, body = d.partition("\n")
        key = unicodedata.normalize("NFC", title.strip())
        if not key or not body.strip() or key in titles:
            raise ValueError("expected distinct titles and nonempty bodies")
        titles.add(key)
    return candidates


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


@dataclass(frozen=True, slots=True)
class PairPlan:
    """Request-local selection. Keep it inside the trusted application."""

    _question: bytes
    _notes: tuple[bytes, ...]
    _decision: PairDecision

    def resolve(self, question: str, candidates: list[str]) -> PairDecision:
        """Revalidate selected content against up to five currently authorized notes."""
        if (
            type(question) is not str
            or len(question) > 4096
            or _digest(question) != self._question
        ):
            raise ValueError("plan belongs to a different question")
        current = _snapshot(candidates, resolving=True)
        d = self._decision
        if d.abstain:
            return d
        matches = tuple(i for i, note in enumerate(current) if _digest(note) in self._notes)
        return PairDecision(matches if len(matches) == 2 else (), d.p_value, d.partial_p_value)


def pin_pair(
    question: str, candidates: list[str], *, alpha: float = 0.015, partial_alpha: float = 0.072
) -> PairPlan:
    """Pin a choice before reranking or refetching. Never substitute another document."""
    notes = _snapshot(candidates)
    decision = select_pair(question, notes, alpha=alpha, partial_alpha=partial_alpha)
    return PairPlan(
        _digest(question), tuple(_digest(notes[i]) for i in decision.indices), decision
    )
