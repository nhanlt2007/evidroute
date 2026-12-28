"""Equal-output, prepared matrix comparisons for small and larger evidence pools."""

import json
import os

import numpy as np
from batch import measure
from evidroute import Evidence, prepare_queries


def compare(n, count=1024):
    rng = np.random.default_rng(123)
    rows = rng.normal(size=(n, 768))
    raw = rng.normal(size=(count, 768))
    docs = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    basis, r = np.linalg.qr(docs.T, mode="reduced")
    inverse = np.linalg.inv(r)
    space = Evidence(rows)
    x = raw / np.sqrt(np.einsum("ij,ij->i", raw, raw))[:, None]
    prepared = prepare_queries(raw)

    def output(residual, cos):
        idx = cos.argmax(axis=1)
        return np.column_stack((residual, cos[np.arange(len(x)), idx], idx))

    def direct():
        residual = np.linalg.norm(x - (x @ basis) @ basis.T, axis=1)
        return output(residual, x @ docs.T)

    def qr():
        cos = x @ docs.T
        u = cos @ inverse
        return output(np.sqrt(np.maximum(0, 1 - np.einsum("ij,ij->i", u, u))), cos)

    def rust():
        return np.asarray(space.score_matrix(prepared))

    reference = direct()
    for fn in (rust, qr):
        np.testing.assert_allclose(fn(), reference, rtol=0, atol=1e-10)
    return {fn.__name__: measure(fn) for fn in (direct, qr, rust)}


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "rayon_threads": os.getenv("RAYON_NUM_THREADS", "auto"),
                "numpy": np.__version__,
                "pools": {n: compare(n) for n in (5, 32)},
            },
            indent=2,
        )
    )
