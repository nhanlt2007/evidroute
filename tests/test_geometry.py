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
    k = min(limit or shape[0], np.sum(s > 1e-6 * s[0]))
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


def test_truncating_near_duplicates_does_not_change_the_decision():
    rows = [[-1.790463626597005, 0.8193855123499213], [-1.7904636265970086, 0.8193855123499203]]
    x = [-0.9796572910959171, 0.2006778313681147]
    model = Evidence(rows)
    score = model.score(x)
    assert model.rank == 1
    assert score.residual == pytest.approx(0.22519028768051305, abs=2e-11)
    assert not score.accepts(max_residual=0.2, min_cosine=0.6)


@pytest.mark.parametrize("dtype", ["float32", "float64", ">f8"])
def test_buffer_matches_list_for_strided_inputs(dtype):
    rng = np.random.default_rng(71)
    data = rng.normal(size=(7, 514)).astype(dtype)[:, ::2]
    v = rng.normal(size=257).astype(dtype)[::-1]
    expected = Evidence(data.tolist()).score(v.tolist())
    assert Evidence(data).score(v) == expected
    assert Evidence(np.asfortranarray(data)).score(v.copy()) == expected


def test_default_truncates_unstable_direction_but_allows_explicit_retention():
    rows = [[1, 0], [1, 1e-8]]
    assert Evidence(rows).rank == 1
    assert Evidence(rows, rtol=1e-10).rank == 2


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_float_buffers_validate_shapes_and_nonfinite(dtype):
    model = Evidence(np.eye(3, dtype=dtype))
    for x in (np.zeros(3), np.full(3, np.nan), np.full(3, np.inf), np.ones((3, 1))):
        with pytest.raises(ValueError):
            model.score(x.astype(dtype))
    with pytest.raises(ValueError):
        Evidence(np.ones((2, 3, 1), dtype=dtype))


def test_invalid_native_buffer_lengths():
    from evidroute import _native

    space = _native.Subspace([[1, 0]], 1, 1e-6)
    for width in (0, 3, 4, 8, 9):
        with pytest.raises(ValueError):
            space.score_buffer(bytes(7), width)
        with pytest.raises(ValueError):
            _native.Subspace.from_buffer(bytes(7), 1, width, 1, 1e-6)
    for n in (0, 129):
        with pytest.raises(ValueError):
            _native.Subspace.from_buffer(bytes(n * 8), 1, 8, 1, 1e-6)


@pytest.mark.parametrize("rtol", [None, 1e-10])
def test_near_duplicates_conditioned_reference(rtol):
    # Same 320 cases as the audit. Default has a fixed tolerance. An opt-in
    # near-null direction amplifies rounding errors in proportion to sigma_1 / sigma_k.
    rng = np.random.default_rng(104)
    for size in (2, 8, 128, 768):
        for delta in (1e-8, 1e-10, 1e-12, 1e-14):
            for _ in range(20):
                docs = rng.normal(size=(2, size))
                docs[1] = docs[0] + rng.normal(size=size) * delta
                x = rng.normal(size=size)
                x /= np.linalg.norm(x)
                model = Evidence(docs) if rtol is None else Evidence(docs, rtol=rtol)
                a = docs / np.linalg.norm(docs, axis=1, keepdims=True)
                _, s, vt = np.linalg.svd(a, full_matrices=False)
                basis = vt[s > (1e-6 if rtol is None else rtol) * s[0]]
                assert model.rank == len(basis)
                expected = np.linalg.norm(x - basis.T @ (basis @ x))
                tol = (
                    2e-11
                    if rtol is None
                    else max(2e-11, 8 * np.finfo(float).eps * s[0] / s[len(basis) - 1])
                )
                assert abs(model.score(x).residual - expected) < tol


def test_citation_resolution_is_all_or_nothing():
    from evidroute import resolve_citations

    docs = ["One", "Two", " ", "x" * 16385, None]
    assert resolve_citations(docs, [1, 0]) == ("Two", "One")
    for bad in (
        [],
        [0, 0],
        [0, 2],
        [True],
        [0, 3],
        [4],
        [0, -1],
        ["0"],
        [0, 0.0],
        ["bad"],
        [[0]],
        "1",
        None,
        [0] * 129,
    ):
        assert resolve_citations(docs, bad) is None


@pytest.mark.parametrize("kind", ["dense", "dependent", "ill_conditioned"])
def test_tiled_projection_matches_direct_svd(kind):
    from dataclasses import astuple

    rng = np.random.default_rng(409)
    docs = rng.normal(size=(32, 768))
    if kind != "dense":
        docs[1] = docs[0] + (1e-4 if kind == "ill_conditioned" else 0) * docs[1]
    space = Evidence(docs)
    x = rng.normal(size=(1027, 768))
    x[0] = docs[0]
    x[4] = docs[5] + 1e-9 * x[4]
    actual = space.score_batch(x)
    assert actual == [astuple(space.score(row)) for row in x]
    unit = docs / np.linalg.norm(docs, axis=1, keepdims=True)
    basis, s, _ = np.linalg.svd(unit.T, full_matrices=False)
    basis = basis[:, s > 1e-6 * s[0]]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    ref = np.linalg.norm(x - (x @ basis) @ basis.T, axis=1)
    np.testing.assert_allclose(np.array(actual)[:, 0], ref, rtol=0, atol=1e-10)
    x[6, 0] = np.nan
    with pytest.raises(ValueError):
        space.score_batch(x)


@pytest.mark.parametrize("d,n", [(1, 1), (5, 7), (33, 4), (128, 8), (769, 9)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_prepared_snapshot_and_reuse(d, n, dtype):
    from evidroute import prepare_queries

    rng = np.random.default_rng(77)
    x = rng.normal(size=(19, d)).astype(dtype)[::-1]
    original = x.copy()
    queries = prepare_queries(x)
    x[:] = np.nan
    for _ in range(2):
        space = Evidence(rng.normal(size=(n, d)))
        assert space.score_batch(queries) == space.score_batch(original)
    with pytest.raises(ValueError):
        Evidence(np.ones((1, d + 1))).score_batch(queries)


def test_bad_prepared_inputs():
    from evidroute import _native, prepare_queries

    for bad in (
        [],
        np.ones((1, 0)),
        np.empty((0, 4)),
        np.ones((4,)),
        np.ones((65537, 1)),
        np.zeros((4, 3)),
        np.full((9, 12), np.inf),
        np.full((9, 12), np.nan),
    ):
        with pytest.raises(ValueError):
            prepare_queries(bad)
    for data, width, d in [(b"", 8, 1), (b"x", 8, 1), (b"x" * 16, 0, 0), (b"x" * 16, 8, 8193)]:
        with pytest.raises(ValueError):
            _native.QueryBatch(data, d, width)


def test_inconsistent_length_rejected_before_copy():
    class WrongLength(np.ndarray):
        def __len__(self):
            return 1

    with pytest.raises(ValueError, match="128 passages"):
        Evidence(np.ones((129, 2)).view(WrongLength))
    with pytest.raises(ValueError, match="same dimension"):
        Evidence([[1.0]]).score(np.ones(2).view(WrongLength))


@pytest.mark.parametrize("shape", [(1, 1), (2, 5), (3, 7), (4, 8), (5, 127), (32, 768)])
def test_simd_tile_and_tail_against_scalar(shape):
    from dataclasses import astuple

    from evidroute import prepare_queries

    rng = np.random.default_rng(876)
    space = Evidence(rng.normal(size=shape))
    x = rng.normal(size=(37, shape[1]))
    x[3] *= 1e-300
    x[4] *= 1e290
    scalar = [astuple(space.score(row)) for row in x]
    assert space.score_batch(x) == space.score_batch(prepare_queries(x)) == scalar


@pytest.mark.parametrize("sources", [1, 4, 5, 6, 32, 128])
@pytest.mark.parametrize("rows", [1, 3, 4, 17])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_packed_matrix_exactness_and_ownership(sources, rows, dtype):
    from evidroute import prepare_queries

    rng = np.random.default_rng(286)
    docs = rng.normal(size=(sources, 49)).astype(dtype)
    if sources == 6:
        docs[1] = docs[0]
    space = Evidence(docs)
    x = rng.normal(size=(rows, 49)).astype(dtype)
    x[0] = docs[0]
    prepared = prepare_queries(x)
    expected = np.asarray(space.score_batch(prepared))
    matrix = space.score_matrix(prepared)
    assert matrix.readonly and matrix.shape == (rows, 3) and matrix.format == "d"
    assert matrix.c_contiguous
    with pytest.raises(TypeError):
        matrix[0, 0] = 5.0
    del prepared, space
    np.testing.assert_array_equal(np.asarray(matrix), expected)


def test_packed_rejects_incompatible_snapshot():
    from evidroute import prepare_queries

    space = Evidence([[1, 0]])
    with pytest.raises(TypeError):
        space.score_matrix(np.ones((1, 2)))
    with pytest.raises(ValueError, match="dimension"):
        space.score_matrix(prepare_queries(np.ones((2, 1))))


@pytest.mark.parametrize("n", [1, 3, 4, 5, 7, 32])
@pytest.mark.parametrize("dim", [128, 769, 8192])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_prepared_matches_full_rows(n, dim, dtype):
    from evidroute import prepare_queries

    rng = np.random.default_rng(1342)
    docs = rng.normal(size=(n, dim)).astype(dtype)
    x = np.zeros((19, dim), dtype=dtype)
    for row in x:
        row[rng.choice(dim, min(16, dim // 32), replace=False)] = rng.normal(
            size=min(16, dim // 32)
        )
    x[0] = 0
    x[0, -1] = 1
    x[1] = 0
    x[1, 1:4] = (3, 2, -1)
    docs[0] = x[1]
    space = Evidence(docs)
    prepared = prepare_queries(x)
    expected = np.asarray(space.score_batch(prepared))
    actual = np.asarray(space.score_matrix(prepared))
    np.testing.assert_array_equal(actual, expected)
    assert actual[1, 0] < 1e-12
    # The sparse index must preserve the snapshot. Reusing it after mutation
    # of the Python input must not change the old scores.
    x[:] = np.nan
    np.testing.assert_array_equal(space.score_matrix(prepared), expected)


def test_sparse_truncated_and_mixed_density_fallbacks():
    from evidroute import prepare_queries

    rng = np.random.default_rng(909)
    docs = rng.normal(size=(5, 768))
    x = np.eye(9, 768)
    for rank in (2, 5):
        space = Evidence(docs, rank=rank)
        for mixed in (False, True):
            rows = x.copy()
            if mixed:
                rows[-1] = docs[0]
            q = prepare_queries(rows)
            np.testing.assert_array_equal(space.score_matrix(q), space.score_batch(q))


@pytest.mark.parametrize("n", [1, 4, 5, 6, 31, 32, 33, 64, 127, 128])
@pytest.mark.parametrize("count", [1, 4, 7, 36])
def test_dense_tile_boundaries(n, count):
    from evidroute import prepare_queries

    rng = np.random.default_rng(77 + n)
    docs = rng.standard_normal((n, 513))
    queries = rng.standard_normal((count, 513))
    queries[-1] = docs[0]
    space = Evidence(docs)
    prepared = prepare_queries(queries)
    scalar = [(r.residual, r.cosine, r.nearest) for r in map(space.score, queries)]
    np.testing.assert_array_equal(space.score_batch(prepared), scalar)
    np.testing.assert_array_equal(space.score_matrix(prepared), scalar)
    assert scalar[-1][0] < 1e-10
