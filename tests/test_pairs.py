import itertools
import json
from pathlib import Path

import pytest
from evidroute import pairs, select_pair

QUESTION = "Which state contains the birthplace of Grace Hopper?"
NOTES = [
    "Grace Hopper\nGrace Hopper was born in New York City.",
    "New York City\nNew York City is in New York State.",
    "Sydney\nSydney is in Australia.",
    "Pizza\nItalian dish.",
    "Nepal\nHimalayas.",
]


def test_pairs_are_order_independent():
    expected = select_pair(QUESTION, NOTES)
    assert expected.indices == (0, 1)
    for perm in itertools.permutations(range(5)):
        d = select_pair(QUESTION, [NOTES[i] for i in perm])
        assert {perm[i] for i in d.indices} == {0, 1}
        assert d.p_value == expected.p_value


def test_no_query_evidence_despite_mutually_supporting_titles():
    for query in ("Which physicist received the Nobel Prize in 1921?", "the", "🔥"):
        assert select_pair(query, NOTES, alpha=0.99999).abstain


def test_calibration_boundary_and_ties(monkeypatch):
    d = select_pair(QUESTION, NOTES)
    assert 0 < d.p_value < 0.015
    assert select_pair(QUESTION, NOTES, alpha=d.p_value) == d
    assert select_pair(QUESTION, NOTES, alpha=d.p_value / 2).abstain
    monkeypatch.setattr(pairs, "_predict", lambda model, row: 9999)
    assert select_pair(QUESTION, NOTES).abstain


@pytest.mark.parametrize("alpha", [0, 1, True, float("nan"), float("inf"), None])
def test_invalid_threshold(alpha):
    with pytest.raises(ValueError):
        select_pair(QUESTION, NOTES, alpha=alpha)


@pytest.mark.parametrize(
    "bad", [None, "", " \nx", "title", "title\n ", "x\n" + "x" * 16384, NOTES[0]]
)
def test_invalid_note(bad):
    with pytest.raises(ValueError):
        select_pair(QUESTION, [*NOTES[:4], bad])


def test_input_bounds():
    for q in (" ", None, "x" * 4097):
        with pytest.raises(ValueError):
            select_pair(q, NOTES)
    for pool in (None, NOTES[:4], NOTES * 2):
        with pytest.raises(ValueError):
            select_pair(QUESTION, pool)


def test_archived_counts():
    counts = json.loads((Path(__file__).parents[1] / "benchmarks/pairs.json").read_text())
    for key, r in counts.items():
        n = r["queries"]
        assert 0 <= r["full_pairs"] <= r["opened"] <= n
        assert r["cited"] == 2 * (n - r["refused"] + r["opened"])
        assert 2 * r["full_pairs"] <= r["hits"] <= r["opened"] + r["full_pairs"]
        assert 0 < r["used"] < r["total"]
        if key in ("original", "independent", "validation", "post_freeze"):
            assert r["hits"] / (2 * n) > 0.90
            assert r["refused"] / n > 0.98
