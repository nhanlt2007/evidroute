import itertools
import random

import pytest
from evidroute import Offer, route, select


def test_exhaustive_oracle():
    """Enumerate every dispatch on 500 seeded small instances."""
    rng = random.Random(54)

    def offer():
        return Offer(rng.randrange(9), rng.randrange(8), rng.randrange(11) / 10)

    for _ in range(500):
        pairs = [(offer(), offer()) for _ in range(rng.randint(1, 8))]
        budget, deadline, floor = (
            rng.randrange(1, 40),
            rng.randint(4, 8),
            rng.choice([0, 0.2, 0.5]),
        )
        kwargs = dict(budget=budget, deadline_us=deadline, min_quality=floor)
        feasible = []
        for picks in itertools.product(*pairs):
            cost = sum(v.cost for v in picks)
            if cost <= budget and all(
                v.latency_us <= deadline and v.quality >= floor for v in picks
            ):
                feasible.append((sum(round(10 * v.quality) for v in picks), -cost))
        if not feasible:
            with pytest.raises(ValueError):
                route(pairs, **kwargs)
            continue
        p = route(pairs, **kwargs)
        q, negative_cost = max(feasible)
        assert p.expected_successes == pytest.approx(q / 10)
        assert p.cost == -negative_cost
        assert p.expected_successes <= p.fractional_bound + 1e-10
        selected = [pair[c == "large"] for c, pair in zip(p.choices, pairs, strict=True)]
        assert sum(v.cost for v in selected) == p.cost
        assert sum(v.quality for v in selected) == pytest.approx(p.expected_successes)
        assert all(v.latency_us <= deadline and v.quality >= floor for v in selected)


def test_hard_budget_and_fractional_relaxation():
    requests = [
        (Offer(0, 1, 0), Offer(cost, 1, quality))
        for cost, quality in [(6, 0.7), (5, 0.5), (5, 0.5)]
    ]
    p = route(requests, budget=10, deadline_us=1)
    assert p.choices == ("small", "large", "large")
    assert p.fractional_bound == pytest.approx(1.1)
    assert p.expected_successes == 1
    assert p.cost == 10


def test_invalid_inputs_and_memory_cap():
    with pytest.raises(ValueError):
        route([(Offer(1, 1, 0.5), Offer(2, 1, float("nan")))], budget=4, deadline_us=1)
    with pytest.raises(ValueError, match="too large"):
        route(
            [(Offer(0, 1, 0), Offer(c, 1, 1)) for c in [9_000_000, 9_000_001]],
            budget=10_000_000,
            deadline_us=1,
        )
    with pytest.raises(ValueError):
        route(
            [(Offer(2**64 - 1, 1, 0), Offer(2**64 - 1, 1, 1))] * 2,
            budget=2**64 - 1,
            deadline_us=1,
        )


def test_prefix_never_skips_over_an_expensive_first_choice():
    assert select([1.0, 0.9], [50, 5], gap=0.2, budget=20).indices == ()
    result = select([0.8, 1.0, 1.0, 0.2], [2, 3, 4, 1], gap=0.21, budget=9)
    assert result.indices == (1, 2, 0)
    assert result.tokens == 9
    for scores, lengths in [([0.1], []), ([float("nan")], [2]), ([0.2], [0]), ([1.0], [True])]:
        with pytest.raises(ValueError):
            select(scores, lengths, gap=0.2, budget=99)


def test_calibrated_gap_is_minimal_even_with_unordered_input():
    import math

    from evidroute import calibrate_gap

    samples = [([0.2, 0.8], 1), ([0.75, 0.25], 1), ([0.4], None)]
    fit = calibrate_gap(samples)
    assert (fit.hits, fit.misses, fit.gap) == (2, 1, 0.5)
    for scores, gold in samples[:2]:
        assert gold in select(scores, [1, 1], gap=fit.gap, budget=2).indices
    assert (
        1 not in select(samples[1][0], [1, 1], gap=math.nextafter(fit.gap, 0), budget=2).indices
    )
    for rows in [
        [],
        [([1], None)],
        [([1], True)],
        [([1], -1)],
        [([1, math.nan], 0)],
        [([1e308, -1e308], 1)],
        [([], 0)],
    ]:
        with pytest.raises(ValueError):
            calibrate_gap(rows)
