import hashlib
import math
from pathlib import Path

import pytest
from evidroute import semantic as sem


def test_pin_adapter_and_reject_wrong_content(tmp_path):
    path = Path(__file__).parents[1] / "models" / "relation.safetensors"
    assert sem._checked(path, sem.ADAPTER, 4 << 20)
    f = tmp_path / "tampered"
    f.write_bytes(b"abc")
    with pytest.raises(ValueError):
        sem._checked(f, sem.ADAPTER, 3)
    with pytest.raises(ValueError):
        sem._checked(f, hashlib.sha256(b"abc").hexdigest(), 2)


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan, 3.0])
def test_bad_score_or_tie_refuses(bad):
    assert sem._decide([(3.0, (0, 1)), (bad, (1, 2))], 2).abstain


def test_decision_keeps_pair_or_refuses_both():
    assert sem._decide([], 1.0).abstain
    assert sem._decide([(1.0, (2, 4))], 1.0).abstain
    assert sem._decide([(2.0, (2, 4)), (3.0, (0, 3))], 1.0).indices == (0, 3)


@pytest.mark.parametrize("n", [0, 1, 35, 36, 37, 47, 48, 49, 4096])
def test_token_budget_reserves_both_titles(n):
    row = sem._pack([8] * n, [9] * 1000, [10] * 1000)
    assert len(row) == 256
    assert row[0] == 101 and row.count(102) == 3
    assert row.count(9) == row.count(10) >= 102


def test_no_history_and_no_network_for_empty_shortlist():
    model = sem.SemanticSelector.__new__(sem.SemanticSelector)
    model._tokenizer = None
    docs = [f"{name}\nExample." for name in "ABCDE"]
    assert model.select_pair("Unknown?", docs).abstain
    assert vars(model) == {"_tokenizer": None}
    with pytest.raises(ValueError):
        model.select_pair("Unknown?", docs, strict="yes")
    with pytest.raises(ValueError):
        model.select_pair("Unknown?", docs[:4])


def test_relation_counts_and_frontier(monkeypatch):
    import json

    root = Path(__file__).parents[1] / "benchmarks"
    monkeypatch.syspath_prepend(str(root))
    from eval_semantic import measure

    ids = [0, 1, 2, 3, 4]
    empty = (ids, [])
    good = (ids, [(3.0, (0, 1))])
    case = measure([[good, empty, empty, empty]])
    assert case["default"]["recall"] == case["strict"]["refusal"] == 2
    assert case["hits_above_98_refusal"] == case["refusals_above_90_recall"] == 2
    result = json.loads((root / "semantic.json").read_text())
    for key, n in [("pooled", 7067), ("validation", 5357)]:
        r = result[key]
        assert r["denominator"] == 2 * n
        assert r["default"]["cutoff"] == sem.DEFAULT and r["strict"]["cutoff"] == sem.STRICT
        assert 0 <= r["default"]["refusal"] <= r["strict"]["refusal"] <= 2 * n
        assert 0 <= r["strict"]["recall"] <= r["default"]["recall"] <= 2 * n
        assert r["default"]["recall"] > 1.8 * n
        assert r["strict"]["refusal"] > 1.96 * n
        assert r["default"]["refusal"] <= r["refusals_above_90_recall"]
        assert r["strict"]["recall"] <= r["hits_above_98_refusal"]


@pytest.mark.parametrize("special", [0, 101, 102])
def test_control_id_in_either_source_fails_closed(monkeypatch, special):
    docs = [f"{name}\nExample." for name in "ABCDE"]
    monkeypatch.setattr(sem, "_shortlist", lambda q, d: [(1.0, (0, 1))])
    for location in (0, 1, 2):
        pieces = [[17] for _ in range(6)]
        pieces[location] = [special]
        monkeypatch.setattr(sem, "_tokens", lambda *args, batch=pieces: batch)
        assert sem._prepare("Example?", docs, None) == []


def test_query_history_cannot_supply_missing_evidence(monkeypatch):
    docs = [f"{name}\nExample." for name in "ABCDE"]

    class TestSelector(sem.SemanticSelector):
        def __init__(self):
            self._tokenizer = None

        def _scores(self, groups):
            return [[(tree, ids) for tree, ids, _ in group] for group in groups]

    model = TestSelector()
    monkeypatch.setattr(sem, "_tokens", lambda *args: [[19]] * 6)
    monkeypatch.setattr(
        sem, "_shortlist", lambda q, d: [(5.0, (0, 1))] if d[:2] == tuple(docs[:2]) else []
    )
    for i in range(2):
        assert model.select_pair("Example?", docs).indices == (0, 1)
        missing = docs.copy()
        missing[i] = "F\nNew."
        assert model.select_pair("Example?", missing).abstain
    assert vars(model) == {"_tokenizer": None}
