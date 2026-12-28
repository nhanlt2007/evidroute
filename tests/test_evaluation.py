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


def test_training_expansion_keeps_evaluation_titles_and_questions_out(runner, monkeypatch):
    import eval_public

    def row(question, titles):
        return (
            question,
            dict(title=list(titles), sentences=[["body"]] * 8),
            [0, 1],
            list(range(2, 8)),
        )

    pools = [
        row("held out", "abdefghi"),
        row("blocked gold", "Xbcdefgh"),
        row("too few", "abXYefgh"),
        row("first", "abXdefgh"),
        row("first", "ijklmnop"),
        row("second", "abdefghi"),
    ]
    monkeypatch.setattr(eval_public, "_ordered", lambda path, split: pools)
    known = {"held out"}
    selected = eval_public.sample(None, None, exclude={"X", "Y"}, skip_questions=known)
    assert [q for q, _ in selected] == ["first", "second"]
    assert all([s.splitlines()[0] for s in docs] == list("abdefgh") for _, docs in selected)
    assert not eval_public.sample(None, None, exclude={"X", "Y"}, skip_questions=known)
    assert [q for q, _ in eval_public.sample(None, None, exclude={"X", "Y"})] == [
        "held out",
        "first",
    ]


@pytest.mark.parametrize("i", range(6))
def test_training_group_includes_one_positive_and_four_partial_negatives(runner, monkeypatch, i):
    import itertools

    import train_pairs

    monkeypatch.setattr(
        train_pairs, "features", lambda q, docs: list(itertools.combinations(docs, 2))
    )
    pairs = train_pairs._group((i, ("query", list(range(7)))))
    assert pairs.shape == (8, 2)
    assert pairs.dtype == np.float32
    assert list(pairs[0]) == [0, 1]
    assert [len({0, 1}.intersection(pair)) for pair in pairs[1:4]] == [1, 1, 0]
    assert pairs[4:].tolist() == [[i % 2, d] for d in range(2, 6)]


def test_pooled_replay_matches_direct_counts_and_excludes_validation(runner):
    import json

    archive = json.loads((runner.HERE / "pairs.json").read_text())
    sweep = json.loads((runner.HERE / "pooled.json").read_text())
    parts = [archive[name] for name in ("independent", "post_freeze", "fresh", "holdout_13")]
    assert sweep["denominator"] == 2 * sum(r["queries"] for r in parts)
    for key, refusal, hits in (
        ("default", "partial_refusals", "hits"),
        ("strict", "strict_refusals", "strict_hits"),
    ):
        assert sweep[key]["refusal"]["count"] == sum(r[refusal] for r in parts)
        assert sweep[key]["recall"]["count"] == sum(r[hits] for r in parts)


def test_dense_speedups_use_paired_qr_medians(monkeypatch):
    import json

    root = Path(__file__).parents[1] / "benchmarks"
    monkeypatch.syspath_prepend(str(root))
    from dense import summarize

    synthetic = [
        {"rust": [1, 100], "qr": [20, 100]},
        {"rust": [10, 100], "qr": [20, 100]},
        {"rust": [100, 100], "qr": [3000, 3000]},
    ]
    assert summarize({"sample": synthetic})["summary"]["sample"] == {
        "median_speedup": 20,
        "range": [2, 30],
        "rounds_at_least_20x": 2,
    }
    result = json.loads((root / "dense_repeats.json").read_text())
    assert set(result["rounds"]) == {"5x4", "5x1024", "32x4", "32x1024"}
    assert all(len(rows) == 9 for rows in result["rounds"].values())
    assert summarize(result["rounds"]) == result
