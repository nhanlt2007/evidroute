"""Run each stress group in a fresh process so signals remain visible."""

import subprocess
import sys

import numpy as np
from evidroute import Evidence, Guard, Offer, PassageIndex, route, select, verify_quotes


def reject(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (ValueError, OverflowError, TypeError):
        return
    raise AssertionError(f"unexpected acceptance by {fn}")


def vectors():
    m = Evidence([[1, 0]])
    for row in ([], [0, 0], [1, np.nan], [np.inf, 1], [-np.inf, 1]):
        reject(Evidence, [row])
        reject(m.score, row)
    reject(Evidence, [])
    reject(Evidence, np.empty((0, 5)))
    reject(Evidence, np.empty((2, 0)))
    reject(Evidence, [[1], [1, 2]])
    assert m.score([np.finfo(float).max, 0]).cosine == 1
    assert m.score([0, np.nextafter(0.0, 1.0)]).residual == 1
    print("14 input rejections, 2 finite extremes accepted")


def limits():
    a = np.random.default_rng(51).standard_normal((10000, 1000))
    print("random", a.shape, a.dtype, a.nbytes, "bytes", flush=True)
    reject(Evidence, a)
    reject(Evidence, a.T)
    reject(Evidence, a[:129])
    reject(Evidence, np.ones((1, 8193)))
    print("4 oversize cases rejected before decomposition")


def maximum():
    a = np.random.default_rng(50).standard_normal((128, 8192))
    model = Evidence(a)
    assert model.rank == 128 and model.score(a[0]).residual < 1e-9
    print("128 x 8192 supported boundary fitted and scored")


def agents():
    g = Guard(budget=2)
    p = PassageIndex(["text"])
    for x in (np.nan, np.inf, -np.inf):
        reject(g.reserve, "bad", cost=1, signal=x)
        reject(select, [x], [1], gap=1, budget=10)
        reject(select, [1], [1], gap=x, budget=10)
        reject(p.rank, "q", [x], [1])
        reject(route, [(Offer(1, 1, x), Offer(1, 1, 0.5))], budget=5, deadline_us=1)
    reject(route, [], budget=1, deadline_us=2)
    reject(select, [], [], gap=0, budget=0)
    reject(PassageIndex, [])
    assert verify_quotes([], []) is None
    assert g.reserve("ok", cost=1, signal=1).remaining == 1
    print("18 invalid cases rejected, empty quote abstained, guard state preserved")


def batches():
    rng = np.random.default_rng(7)
    for _ in range(250):
        rows = rng.standard_normal((8, 128))
        rows[-1] = rows[0]
        m = Evidence(rows)
        assert m.rank == 7
        for x in rng.standard_normal((40, 128)):
            z = m.score(x)
            assert 0 <= z.residual <= 1 and -1 <= z.cosine <= 1 and 0 <= z.nearest < 8
    print("250 rank-deficient fits, 10000 finite scores")


if __name__ == "__main__":
    groups = {fn.__name__: fn for fn in (vectors, limits, maximum, agents, batches)}
    if len(sys.argv) > 1:
        groups[sys.argv[1]]()
    else:
        codes = []
        for name in groups:
            proc = subprocess.run(
                [sys.executable, "-X", "faulthandler", __file__, name], timeout=120, check=False
            )
            print(name, "exit", proc.returncode, flush=True)
            codes.append(proc.returncode)
        print(
            "groups",
            len(codes),
            "failures",
            sum(c != 0 for c in codes),
            "signals",
            sum(c < 0 for c in codes),
        )
        sys.exit(int(any(codes)))
