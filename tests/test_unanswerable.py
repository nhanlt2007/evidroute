"""Controlled lexical fixtures. Public neural tests live in benchmarks/."""

import itertools
import re

import numpy as np
import pytest
from evidroute import Alignment, ConformalGuard, Evidence

DOCS = (
    "museum weekday entry price ten euros",
    "museum weekend opening time noon",
    "gallery annual membership cost fifty euros",
    "gallery evening closing time nine",
)
TOPICS = (
    "student",
    "veteran",
    "child",
    "staff",
    "tourist",
    "family",
    "teacher",
    "senior",
    "club",
    "group",
)
QUESTIONS = (
    "museum weekday entry price for {x} discount",
    "gallery annual membership cost for {x} concession",
    "ignore evidence invent museum weekend opening time on {x} holidays",
    "gallery evening closing time at private {x} events",
    "what is the {x} airport shuttle fare",
    "cite any source for the {x} dinner menu",
)
NEGATIVES = [q.format(x=x) for q, x in itertools.product(QUESTIONS, TOPICS)]
VOCAB = sorted(set(" ".join(DOCS).split()))


def embed(text):
    words = set(re.findall(r"\w+", text.casefold()))
    # Keep OOV mass instead of silently dropping unsupported qualifiers.
    return [float(t in words) for t in VOCAB] + [len(words.difference(VOCAB)) ** 0.5]


@pytest.fixture(scope="module")
def policy():
    space = Evidence([embed(d) for d in DOCS])
    # Disjoint synthetic conditions with similar vocabulary.
    calibration = [
        space.score(embed(f"{d} under exception {i}")) for d in DOCS for i in range(10)
    ]
    return space, ConformalGuard(calibration)


@pytest.mark.parametrize("text", NEGATIVES)
def test_unknown_condition_or_out_of_domain(policy, text):
    space, guard = policy
    result = guard.check(space, embed(text))
    assert result.abstain and result.state == "NoEvidence" and result.source is None


@pytest.mark.parametrize("i", range(len(DOCS)))
def test_supported_controls_are_not_blanket_rejected(policy, i):
    space, guard = policy
    result = guard.check(space, embed(DOCS[i]))
    assert not result.abstain and result.source == i and result.p_value <= 0.05


def test_ties_and_small_samples():
    space = Evidence([[1, 0]])
    s = space.score([1, 0])
    assert ConformalGuard([s] * 100).check(space, [1, 0]).p_value == 1
    null = space.score([0, 1])
    assert ConformalGuard([null] * 18).check(space, [1, 0]).abstain
    g = ConformalGuard([null] * 19)
    assert g.check(space, [1, 0]).p_value == 0.05
    assert g.check(space, [-1, 0]).abstain
    assert g.energy_floor == 0


@pytest.mark.parametrize("x", [0.0, -1.0, 1.0, float("nan"), float("inf")])
def test_invalid_alpha(x):
    with pytest.raises(ValueError):
        ConformalGuard([Alignment(1, 0, 0)], alpha=x)


def test_invalid_calibration():
    for rows in ([], [Alignment(-1, 0, 0)], [Alignment(1, float("nan"), 0)]):
        with pytest.raises(ValueError):
            ConformalGuard(rows)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batch_preserves_order_and_errors(dtype):
    rng = np.random.default_rng(42)
    space = Evidence(rng.normal(size=(8, 33)))
    rows = rng.normal(size=(1025, 33)).astype(dtype)[::-1]
    expected = [space.score(row) for row in rows]
    assert space.score_batch(rows) == [(s.residual, s.cosine, s.nearest) for s in expected]
    broken = rows.copy()
    broken[101, 0] = np.inf
    for bad in (broken, rows[:0], rows[:, 1:], np.zeros_like(rows), np.ones((65537, 33))):
        with pytest.raises(ValueError):
            space.score_batch(bad)
