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
        if key in ("original", "independent", "validation", "post_freeze", "fresh"):
            assert r["hits"] / (2 * n) > 0.90
            assert r["refused"] / n > 0.98


def test_plan_checks_both_sources_and_question():
    from evidroute import pin_pair

    plan = pin_pair(QUESTION, NOTES)
    assert plan.resolve(QUESTION, NOTES).indices == (0, 1)
    assert plan.resolve(QUESTION, NOTES[::-1]).indices == (3, 4)
    assert plan.resolve(QUESTION, NOTES[:2]).indices == (0, 1)
    assert plan.resolve(QUESTION, []).abstain
    for missing in (0, 1):
        rest = [d for i, d in enumerate(NOTES) if i != missing]
        assert plan.resolve(QUESTION, rest).abstain
        assert plan.resolve(QUESTION, [*rest, "York\nA city in England."]).abstain
        assert plan.resolve(QUESTION, [*rest, NOTES[missing] + "!"]).abstain
    with pytest.raises(ValueError):
        plan.resolve("A different question", NOTES)
    with pytest.raises(ValueError):
        plan.resolve(QUESTION, [NOTES[0]] * 2)


def test_pinned_abstention_is_sticky():
    from evidroute import pin_pair

    plan = pin_pair(QUESTION, NOTES, partial_alpha=0.0001)
    assert plan.resolve(QUESTION, NOTES).abstain


@pytest.mark.parametrize("value", [0, 1, True, None, float("nan"), float("inf")])
def test_partial_cutoff_validation(value):
    with pytest.raises(ValueError):
        select_pair(QUESTION, NOTES, partial_alpha=value)


def test_partial_tail_boundary_and_empty_terms():
    decision = select_pair(QUESTION, NOTES)
    p = decision.partial_p_value
    assert 0 < p <= 0.08
    assert select_pair(QUESTION, NOTES, partial_alpha=p) == decision
    assert select_pair(QUESTION, NOTES, partial_alpha=p / 2).abstain
    assert select_pair("?", [f"{i}\n!!!" for i in range(5)]).abstain


def test_partial_benchmark_totals():
    counts = json.loads((Path(__file__).parents[1] / "benchmarks/pairs.json").read_text())
    for row in counts.values():
        total = 2 * row["queries"]
        assert 0 <= row["partial_refusals"] <= total
        assert row["partial_refusals"] <= row["strict_refusals"] <= total
        assert row["strict_hits"] <= row["hits"]
        assert row["strict_opened"] <= row["opened"]
    assert counts["post_freeze"]["partial_refusals"] > 3542


def test_strict_replay_matches_direct_scoring():
    for q in (QUESTION, "What is Pizza?", "Where is York?", "New York State"):
        regular = select_pair(q, NOTES)
        strict = select_pair(q, NOTES, partial_alpha=0.025)
        assert strict.indices == (regular.indices if regular.partial_p_value <= 0.025 else ())


def test_direct_selection_has_no_history_dependency(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("no prior plan may enter direct selection")

    monkeypatch.setattr(pairs, "pin_pair", forbidden)
    monkeypatch.setattr(pairs, "_digest", forbidden)
    missing = [*NOTES[1:], "London\nThe capital of England."]
    first = select_pair(QUESTION, missing)
    select_pair(QUESTION, NOTES)
    assert select_pair(QUESTION, missing) == first
    assert first.abstain


def test_sentence_support_is_symmetric_and_handles_empty_tokens():
    notes = [*NOTES[:3], "New York (city)\n!!!", "York\nA city... In England."]
    rows = pairs._sentence_support(QUESTION, notes)
    assert len(rows) == 10 and all(len(row) == 149 for row in rows)
    for permutation in itertools.permutations(range(5)):
        alternate = pairs._sentence_support(QUESTION, [notes[i] for i in permutation])
        order = list(itertools.combinations(range(5), 2))
        for expected, pair in zip(alternate, itertools.combinations(permutation, 2), strict=True):
            assert expected == rows[order.index(tuple(sorted(pair)))]
