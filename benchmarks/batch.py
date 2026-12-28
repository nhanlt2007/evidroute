"""Cached projection against 32 passages. Include input and output conversions."""

import math
import os
import statistics
import time

import numpy as np
from evidroute import Evidence, prepare_queries


def measure(fn, n=100):
    for _ in range(5):
        fn()
    samples = []
    for _ in range(n):
        t = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - t) / 1e3)
    return [
        round(statistics.median(samples), 3),
        round(sorted(samples)[math.ceil(0.99 * n) - 1], 3),
    ]


def batch():
    rng = np.random.default_rng(123)
    rows = rng.normal(size=(32, 768))
    queries = rng.normal(size=(1024, 768))
    space = Evidence(rows)
    docs = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    basis = np.linalg.qr(docs.T, mode="reduced")[0]

    def vectorized(pre_normalized=False):
        x = unit if pre_normalized else queries / np.linalg.norm(queries, axis=1, keepdims=True)
        residual = np.linalg.norm(x - (x @ basis) @ basis.T, axis=1)
        cos = x @ docs.T
        best = cos.argmax(axis=1)
        return list(
            zip(
                residual.tolist(),
                cos[np.arange(len(x)), best].tolist(),
                best.tolist(),
                strict=True,
            )
        )

    transform = np.linalg.inv(np.linalg.qr(docs.T, mode="r"))

    def normalize():
        return queries / np.sqrt(np.einsum("ij,ij->i", queries, queries))[:, None]

    prepared = prepare_queries(queries)
    unit = normalize()

    def numpy_qr(pre_normalized=False):
        # Same well-conditioned QR shortcut as Rust on this seeded workload.
        cos = (unit if pre_normalized else queries) @ docs.T
        if not pre_normalized:
            cos /= np.sqrt(np.einsum("ij,ij->i", queries, queries))[:, None]
        best = cos.argmax(axis=1)
        coordinates = cos @ transform
        residual = np.sqrt(np.maximum(0, 1 - np.einsum("ij,ij->i", coordinates, coordinates)))
        return list(
            zip(
                residual.tolist(),
                cos[np.arange(len(queries)), best].tolist(),
                best.tolist(),
                strict=True,
            )
        )

    def scalar(pre_normalized=False):
        out = []
        for row in unit if pre_normalized else queries:
            x = row if pre_normalized else row / np.linalg.norm(row)
            cos = docs @ x
            k = int(cos.argmax())
            out.append((float(np.linalg.norm(x - basis @ (basis.T @ x))), float(cos[k]), k))
        return out

    def rust():
        return space.score_batch(queries)

    def cached():
        return space.score_batch(prepared)

    for ref in (
        scalar(),
        vectorized(),
        numpy_qr(),
        numpy_qr(True),
        scalar(True),
        vectorized(True),
        cached(),
    ):
        np.testing.assert_allclose(rust(), ref, rtol=0, atol=1e-10)
    return dict(
        rayon_threads=os.getenv("RAYON_NUM_THREADS", "auto"),
        numpy_loop=measure(scalar),
        numpy_batch=measure(vectorized),
        numpy_qr=measure(numpy_qr),
        rust=measure(rust),
        rust_prepare=measure(lambda: prepare_queries(queries)),
        numpy_prepare=measure(normalize),
        rust_prepared=measure(cached),
        numpy_loop_prepared=measure(lambda: scalar(True)),
        numpy_batch_prepared=measure(lambda: vectorized(True)),
        numpy_prepared=measure(lambda: numpy_qr(True)),
    )


if __name__ == "__main__":
    print(batch())
