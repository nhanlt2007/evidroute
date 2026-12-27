from unicodedata import normalize

import numpy as np
import pytest
from evidroute import Evidence, verify_quotes


@pytest.mark.parametrize(
    "shape", [(1, 1), (1, 4), (2, 8), (5, 3), (6, 15), (9, 77), (16, 768), (7, 7)]
)
@pytest.mark.parametrize("limit", [1, 3, None])
def test_svd_against_numpy(shape, limit):
    rng = np.random.default_rng(987)
    x = rng.normal(size=shape)
    if shape[0] > 3:
        x[-1] = x[0]
    e = Evidence(x, rank=limit)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    _, s, v = np.linalg.svd(x, full_matrices=False)
    k = min(limit or shape[0], np.sum(s > 1e-10 * s[0]))
    assert e.rank == k
    assert e.retained == pytest.approx(sum(s[:k] ** 2) / sum(s**2), abs=1e-11)
    for _ in range(5):
        y = rng.normal(size=shape[1])
        y /= np.linalg.norm(y)
        result = e.score(y)
        expected = np.linalg.norm(y - v[:k].T @ (v[:k] @ y))
        assert result.residual == pytest.approx(expected, abs=2e-11)
        assert result.cosine == pytest.approx(max(x @ y), abs=1e-12)
        assert (x @ y)[result.nearest] == pytest.approx(result.cosine, abs=1e-12)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [[]],
        [[0.0, 0.0]],
        [[1.0], [1.0, 1.0]],
        [[1.0, float("inf")]],
        [[float("nan")]],
        [[1.0] * 8193],
        [[1.0]] * 129,
    ],
)
def test_invalid_fit(rows):
    with pytest.raises(ValueError):
        Evidence(rows)


def test_ill_conditioned_and_sign():
    e = Evidence([[1e308, 0], [1.0, 1e-14]])
    assert e.rank == 1
    opposite = e.score([-1e-307, 0])
    assert opposite.residual < 1e-10
    assert not opposite.accepts(max_residual=0.1, min_cosine=0.5)
    assert e.score([1.0, 0.0]).accepts(max_residual=0.1, min_cosine=0.9)
    with pytest.raises(ValueError):
        opposite.accepts(max_residual=float("nan"), min_cosine=0.8)
    for bad in ([0, 0], [1], [1.0, float("nan")]):
        with pytest.raises(ValueError):
            e.score(bad)


def test_verbatim_units_never_lose_negation_or_change_attribution():
    sources = ["Không tăng 7%.", "Doanh thu tăng 7%."]
    assert verify_quotes(sources, [(0, normalize("NFD", sources[0]))]) == (sources[0],)
    for bad in (
        [],
        [(-1, sources[1])],
        [(0, "tăng 7%.")],
        [(0, sources[1])],
        [(0, sources[0]), (1, "Doanh thu tăng 8%.")],
        [(True, sources[1])],
    ):
        assert verify_quotes(sources, bad) is None


def test_malformed_quote_records_abstain():
    for bad in [None, 0, (0,), (0, "x", 1), {"id": 0, "text": "x"}]:
        assert verify_quotes(["x"], [(0, "x"), bad]) is None
