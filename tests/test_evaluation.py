import importlib
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    return importlib.import_module("run_benchmarks")


def test_perfect_separation_and_counts(runner):
    cases = runner.offline()
    for i, (q, d, _, gold, _, _) in enumerate(cases):
        # Controlled vectors have a fixed nonzero gap between positives and nulls.
        q[:] = 0
        q[0] = 1
        d[:] = np.eye(64)[1:6]
        for j in gold:
            d[j, 0] = 1
            d[j] /= np.linalg.norm(d[j])
        logits = np.array([float(k in gold) for k in range(5)])
        cases[i] = (*cases[i][:4], logits, 100.0)
    rows = runner.evaluate(cases)
    base = rows["RAG · all five"]
    assert (base["rejected"], base["cited"], base["hits"]) == (
        0,
        10 * runner.TEST,
        2 * runner.TEST,
    )
    assert base["used"] == base["total"]
    for key in ("EvidRoute · geometry", "BGE + null calibration"):
        r = rows[key]
        assert r["answerable_released"] == r["rejected"] == runner.TEST
        assert r["hits"] == r["required"] == r["cited"] == 2 * runner.TEST
        assert 0 < r["used"] < r["total"]


def test_seeded_fallback_does_not_substitute_for_public_results(runner, monkeypatch):
    rows = runner.evaluate(runner.offline())
    assert set(rows) == {"RAG · all five", "EvidRoute · geometry"}
    monkeypatch.setattr(sys, "argv", ["eval", "--write"])
    with pytest.raises(SystemExit):
        runner.main()
    with pytest.raises(ValueError):
        runner.evaluate(runner.offline()[1:])


def test_public_report_is_reproducible_from_counts(runner):
    import json

    data = json.loads((runner.HERE / "results.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    assert len(rows) == 4
    for r in rows.values():
        assert r["total"] == rows["RAG · all five"]["total"]
        assert r["required"] == 2 * runner.TEST
        assert 0 <= r["hits"] <= min(r["required"], r["cited"])
        assert 0 <= r["used"] <= r["total"]
        assert 0 <= r["rejected"] <= runner.TEST
        assert 0 < r["p50"] <= r["p99"]
    text = runner.report(rows, data["batch"], data["environment"]["device"])
    assert text == (runner.HERE / "RESULTS.md").read_text(encoding="utf-8")


def test_partial_probe_retains_one_gold_title_per_trial(runner, monkeypatch):
    module = importlib.import_module("eval_pairs")
    seen = []

    def decide(question, notes):
        from evidroute import PairDecision

        seen.append(set(notes))
        return PairDecision((), 1.0)

    monkeypatch.setattr(module, "select_pair", decide)
    assert module.partial_refusals([("question", list("ABCDEFG"))], [0]) == dict(
        partial_refusals=2, strict_refusals=2
    )
    assert seen == [set("ACDEF"), set("BCDEF")]


def test_cutoff_sweep_applies_ties_and_strict_targets(runner):
    from collections import Counter

    from frontier import frontier

    stats = frontier(
        Counter({0.01: 90, 0.02: 5, 0.03: 2}), Counter({0.01: 1, 0.02: 1, 0.03: 3}), 100
    )
    assert stats["hits_above_98_refusal"] == 90
    assert stats["refusals_above_90_recall"] == 98
    assert frontier(Counter(), Counter(), 10)["refusals_above_90_recall"] is None


def test_direct_cutoffs_match_archived_replay(runner):
    import json

    from frontier import interval

    archive = json.loads((runner.HERE / "pairs.json").read_text())["holdout_13"]
    sweep = json.loads((runner.HERE / "frontier.json").read_text())
    assert sweep["denominator"] == 2 * archive["queries"]
    for key, refusal, hits in (
        ("default", "partial_refusals", "hits"),
        ("strict", "strict_refusals", "strict_hits"),
    ):
        assert sweep[key]["refusal"]["count"] == archive[refusal]
        assert sweep[key]["recall"]["count"] == archive[hits]
    assert interval([2, 2, 2]) == [100.0, 100.0]
    assert interval([1, 1, 1]) == [50.0, 50.0]
    assert interval([0, 0, 0]) == [0.0, 0.0]
