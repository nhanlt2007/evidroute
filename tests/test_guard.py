import math

import pytest
from evidroute import Guard


@pytest.mark.parametrize("period", range(1, 9))
def test_loop_detection(period):
    guard = Guard(budget=50, max_steps=50)
    for n in range(period * 3):
        step = guard.reserve(str(n % period), cost=1, signal=0.95)
        if n < period * 3 - 1:
            assert step.action == "continue"
    assert step.reason == "cycle" and step.remaining == 51 - 3 * period
    assert guard.reserve("new", cost=1, signal=1.0) == step


def test_kalman_and_beta_independent_reference():
    guard = Guard(budget=100, min_signal=0, max_std=1, repeats=4)
    mu, var = 0.5, 0.25
    for i, z in enumerate([0.1, 0.8, 0.4, None, 0.93]):
        var += 0.01
        if z is not None:
            k = var / (var + 0.04)
            mu += k * (z - mu)
            var *= 1 - k
        s = guard.reserve(str(i), signal=z, outcome=i % 2 == 0, cost=4)
        assert s.action == "continue"
        assert s.mean == pytest.approx(mu)
        assert s.std == pytest.approx(math.sqrt(var))
        assert s.reliability == pytest.approx((2 + i // 2) / (i + 3))


def test_limits_and_retries():
    g = Guard(budget=5)
    assert g.reserve("a", signal=0.9, cost=5).remaining == 0
    assert g.reserve("b", signal=0.9, cost=1).reason == "budget"
    g = Guard(budget=10, max_steps=1)
    assert g.reserve("a", signal=1.0, cost=1).action == "continue"
    assert g.reserve("b", signal=1.0, cost=0).reason == "step_limit"
    for kwargs, signal, outcome, why in [
        ({}, None, None, "uncertain"),
        ({}, 0.1, True, "low_signal"),
        ({"min_reliability": 0.5}, 0.95, False, "low_reliability"),
    ]:
        g = Guard(budget=8, max_retries=1, **kwargs)
        for action in ["retry", "stop"]:
            s = g.reserve("probe", signal=signal, outcome=outcome, cost=1)
            assert (s.action, s.steps, s.remaining, s.reason) == (action, 0, 8, why)


def test_invalid_observation_is_atomic():
    g = Guard(budget=100)
    for key, cost, signal in [
        ("", 2, 0.8),
        ("x", 5, float("nan")),
        ("x", -2, 1.0),
        ("x", 1, 2.0),
    ]:
        with pytest.raises(ValueError):
            g.reserve(key, cost=cost, signal=signal)
    assert g.reserve("ok", cost=1, signal=0.95) == Guard(budget=100).reserve(
        "ok", cost=1, signal=0.95
    )
