"""Separate sparse workload. Both QR references share the same cached inverse."""

import json
import os

import numpy as np
from batch import measure
from evidroute import Evidence, prepare_queries


def compare_sparse(n, dim, nonzeros=16):
    rng = np.random.default_rng(123)
    rows = rng.normal(size=(n, dim))
    ids = np.array([np.sort(rng.choice(dim, nonzeros, replace=False)) for _ in range(1024)])
    raw = np.zeros((1024, dim))
    raw[np.arange(len(raw))[:, None], ids] = rng.normal(size=ids.shape)
    docs = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    by_feature = np.ascontiguousarray(docs.T)
    space = Evidence(rows)
    inverse = np.linalg.inv(np.linalg.qr(docs.T, mode="r"))
    x = raw / np.sqrt(np.einsum("ij,ij->i", raw, raw))[:, None]
    vals = np.take_along_axis(x, ids, axis=1)
    prepared = prepare_queries(raw)

    def finish(cos):
        u = cos @ inverse
        idx = cos.argmax(axis=1)
        residual = np.sqrt(np.maximum(0, 1 - np.einsum("ij,ij->i", u, u)))
        return np.column_stack((residual, cos[np.arange(len(x)), idx], idx))

    def dense_qr():
        return finish(x @ docs.T)

    def sparse_qr():
        return finish(np.einsum("ij,ijk->ik", vals, by_feature[ids]))

    def rust():
        return np.asarray(space.score_matrix(prepared))

    ref = dense_qr()
    for fn in (sparse_qr, rust):
        np.testing.assert_allclose(fn(), ref, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(rust(), space.score_batch(prepared))
    return {fn.__name__: measure(fn) for fn in (dense_qr, sparse_qr, rust)}


def run():
    return {f"{n} × {dim}": compare_sparse(n, dim) for dim in (768, 8192) for n in (5, 32)}


if __name__ == "__main__":
    print(json.dumps(dict(threads=os.getenv("RAYON_NUM_THREADS", "auto"), pools=run()), indent=2))
