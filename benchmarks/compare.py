"""Cached evidence scoring, including cosine and nearest neighbor. Time each input layout separately."""

import json
import math
import operator
import platform
import statistics
import time
from importlib.metadata import version

import numpy as np
from evidroute import Evidence


def measure(fn, data, n):
    for i in range(64):
        fn(data[i])
    times = []
    for i in range(n):
        x = data[i % 64]
        t = time.perf_counter_ns()
        fn(x)
        times.append((time.perf_counter_ns() - t) / 1000)
    return dict(
        n=n, median_us=statistics.median(times), p95_us=sorted(times)[math.ceil(0.95 * n) - 1]
    )


def compare():
    rng = np.random.default_rng(2027)
    docs = rng.standard_normal((8, 768))
    queries = rng.standard_normal((64, 768))
    rows = docs.tolist()
    xs = queries.tolist()
    rust = Evidence(rows)
    unit = docs / np.linalg.norm(docs, axis=1, keepdims=True)
    _, s, vt = np.linalg.svd(unit, full_matrices=False)
    basis = vt[s > s[0] * 1e-6]
    vectors = unit.tolist()
    axes = basis.tolist()

    def numpy_score(v):
        x = np.asarray(v, dtype=np.float64)
        x = x / np.linalg.norm(x)
        cosine = unit @ x
        idx = int(np.argmax(cosine))
        residual = x - basis.T @ (basis @ x)
        return float(np.linalg.norm(residual)), float(cosine[idx]), idx

    def python_score(v):
        norm = math.sqrt(sum(map(operator.mul, v, v)))
        x = [i / norm for i in v]
        cos = [sum(map(operator.mul, x, row)) for row in vectors]
        idx = cos.index(max(cos))
        err = x.copy()
        for b in axes:
            w = sum(map(operator.mul, x, b))
            err = [a - w * y for a, y in zip(err, b, strict=True)]
        return math.sqrt(sum(map(operator.mul, err, err))), cos[idx], idx

    errors = []
    for x in [*xs, *queries]:
        ref = numpy_score(x)
        m = rust.score(x)
        for r, c, i in [(m.residual, m.cosine, m.nearest), python_score(list(map(float, x)))]:
            assert i == ref[2]
            errors.extend([abs(r - ref[0]), abs(c - ref[1])])
    assert max(errors) < 1e-10
    timings = {}
    for layout, data in [("list", xs), ("ndarray", queries)]:
        rust_time = measure(rust.score, data, 5000)
        np_time = measure(numpy_score, data, 5000)
        times = {"evidroute": rust_time, "numpy": np_time}
        if layout == "list":
            times["python"] = measure(python_score, data, 512)
        for t in times.values():
            t["baseline_over_rust"] = round(t["median_us"] / rust_time["median_us"], 4)
        timings[layout] = times
    return dict(
        platform=platform.system(),
        arch=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        evidroute=version("evidroute"),
        max_abs_error=max(errors),
        timings=timings,
    )


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
