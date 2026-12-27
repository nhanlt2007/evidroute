# EvidRoute

[![CI](https://github.com/nhanlt2007/evidroute/actions/workflows/ci.yml/badge.svg)](https://github.com/nhanlt2007/evidroute/actions/workflows/ci.yml) · [MIT](LICENSE) · [Python example](examples/agent.py) · [Benchmark protocol](benchmarks/README.md) · [Tiếng Việt](#tiếng-việt)

**How much evidence should you send to an agent, and when should it stop?** EvidRoute makes these decisions locally from retrieval scores, embeddings and model profiles you already have. Rust core, typed Python interface, zero Python runtime dependencies. No judge model, API keys or network calls.

```python
from evidroute import select
context = select([0.92, 0.90, 0.61], [120, 90, 320], gap=0.04, budget=256)
print(context.indices, context.tokens)  # (0, 1) 210
```

![XQuAD-vi, 80 development questions. Hybrid excerpts saved 84.36% of passage tokens and kept all 80 labeled answer spans.](benchmarks/context.svg)

On the **original 80 Vietnamese XQuAD queries**, hybrid excerpts retained the annotated answer at its original position in the correct document **80/80** times. The selected text used **14,397 tokens instead of 92,035**. This set informed development. An additional 294 questions from the same articles achieved **284/294 answer spans retained** and **83.80% fewer passage tokens**. Neither run measures generated answers or the entire prompt.

## Retrieve beyond the initial top five

```python
from evidroute import PassageIndex

docs = ["Vé ngày giá 30.000 đồng.", "Ga mở cửa lúc 5 giờ."]
index = PassageIndex(docs)
# Supply cosines in index.passages and index.sentences order.
ranking = index.rank("Giá vé ngày?", [0.88, 0.42], [0.92, 0.51])
spans = index.extract(ranking, [10, 8])
assert [docs[x.source][x.start:x.end] for x in spans] == [docs[0]]
```

Index all authorized passages and their sentences once. For each query supply both sets of scores from your encoder. The scorer combines paragraph similarity, sentence similarity and IDF-weighted term coverage. It keeps the strongest sentences and their predecessors for context. Always use the original strings when resolving offsets.

The initial top five missed a source ranked 12th. On this same split, forwarding all hybrid candidate paragraphs used 19,347 tokens, saving 78.98%. Extracting relevant sentences raised savings to **84.36%**. In 57 cases the complete annotated paragraph survived. In the other 23 a verbatim excerpt contained the entire answer span.

In a separate missing-source experiment, thresholding `ranking.support(candidate_ids)` rejected **74/80** negative sets and accepted **71/80** positive sets. The cosine baseline scored 67/80 and 56/80 respectively. Calibrate on your own positive and negative sets. The gate is optional and was evaluated separately from extraction. [Methods, limitations and raw counts](benchmarks/README.md#hybrid-excerpt-audit).

## Run locally

Use CPython 3.10+, a current stable Rust toolchain, Git and a native linker. Build from this repository. There is no PyPI release.

```sh
git clone https://github.com/nhanlt2007/evidroute.git
cd evidroute
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/agent.py
```

The [offline example](examples/agent.py) chooses between two models, checks an altered Vietnamese fare, then stops at the budget limit. Its input vectors and offers are illustrative.

## Fit the context policy

Each example contains the retrieval scores and the zero-based index of the annotated passage. Use `None` for retrieval misses. Calibrate separately for each retriever and domain.

```python
from evidroute import calibrate_gap, select

fit = calibrate_gap([([0.92, 0.89], 1), ([0.75, 0.71], 0), ([0.8], None)])
assert (fit.hits, fit.misses) == (2, 1)
chosen = select([0.78, 0.80, 0.31], [90, 120, 320], gap=fit.gap, budget=256)
assert chosen.indices == (1, 0)
```

The smallest gap preserving all observed hits is the largest difference between a winning score and the corresponding gold score. One outlier can make this permissive. A tight token cap can still discard relevant evidence. `select` sorts stably and stops at the first cap or gap violation. An oversized first passage yields an empty result. Reserve space separately for instructions, separators and output.

## Check alignment and quoted answers

```python
from evidroute import Evidence, verify_quotes

space = Evidence([[1, 0, 0], [0, 1, 0]])
score = space.score([-1, 0, 0])
assert score.residual < 1e-10
assert not score.accepts(max_residual=0.2, min_cosine=0.6)

sources = ["Doanh thu không tăng 7%."]
assert verify_quotes(sources, [(0, "Doanh thu tăng 7%.")]) is None
```

- **Geometry.** Fit once, then score many queries or claim vectors in the same embedding space. For normalized `x` and the retained left singular vectors `U` of the normalized passage columns, the residual is `‖x − U(Uᵀx)‖₂`. A reversed vector lies in the same span. Check the signed nearest cosine as well. A full-dimensional span gives every vector a near-zero residual.
- **Numerics.** Inputs are scaled before normalization. Four-lane SIMD dot products handle the remaining elements with a scalar tail. The thin, uncentered SVD drops singular values at or below `σ₁ × max(rtol, max(d,n) × ε)`. `rank` caps the remaining basis size. `retained` measures squared singular-value energy.
- **Abstention.** In a controlled missing-source test, projection alone still accepted **12 of 80** negative sets. Cosine alone had better balanced accuracy. Use labeled validation before setting thresholds. Neither signal establishes factual entailment.
- **Verbatim mode.** `verify_quotes` returns the original complete units, in order, only if every supplied index and quote matches after Unicode NFC normalization. Empty or mismatched answers return `None`. Display only the returned units. A faithful quote can still be irrelevant or come from an incorrect source.

## Stop loops before spending

```python
from evidroute import Guard

guard = Guard(budget=10, repeats=2)
first = guard.reserve("search:station:page1", cost=3, signal=0.9)
assert first.action == "continue" and first.remaining == 7
again = guard.reserve("search:station:page1", cost=3, signal=0.9)
assert (again.action, again.reason, again.remaining) == ("stop", "cycle", 7)
```

Create one guard per episode. Only `continue` authorizes the proposed cost. On `retry` collect a new observation without executing the blocked action. A `stop` is permanent. Use a stable key for action and state, excluding timestamps. The guard detects repeated suffixes of period 1–8, including retries, and enforces step and spend caps.

A scalar Kalman filter starts at mean 0.5 and variance 0.25. The random walk adds `process` variance on each observation. A signal in [0,1] updates the mean and variance with measurement variance `noise` and a Joseph covariance update. `None` skips that measurement. Separately, `outcome` can report one newly observed success or failure. The Beta(1,1) posterior mean is `(successes + 1) / (observations + 2)`. These are monitoring signals. Supply independent observations and calibrate limits against your own traces.

## Allocate a shared budget

```python
from evidroute import Offer, route

plan = route([
    (Offer(1, 12000, 0.92), Offer(5, 54000, 0.96)),
    (Offer(1, 12000, 0.47), Offer(5, 54000, 0.89)),
], budget=6, deadline_us=60000)
assert plan.choices == ("small", "large")
assert plan.cost == 6 and plan.expected_successes == 1.81
```

Provide `Offer(cost, latency_us, quality)` pairs per request using your own estimates. The router filters each offer by deadline and minimum quality, then maximizes summed quality at minimum cost on ties. Quality and its floor are rounded to millionths. Expected successes are meaningful when quality estimates are calibrated probabilities.

The fractional relaxation supplies an upper bound. Exact 0/1 dynamic programming chooses executable upgrades from the cheapest feasible baseline. The budget is shared across requests. The deadline applies per offer and excludes queueing. Infeasible plans and oversized tables raise `ValueError`. [Tests](tests/test_routing.py) compare the solver to exhaustive enumeration on 500 seeded batches.

## CPU measurements

Single-threaded release wheel, macOS arm64, CPython 3.12.16. Warm runs include the Python boundary and exclude embedding, tokenization and model calls. Larger inputs may take longer than a millisecond.

| Operation | Median | p95 |
| --- | ---: | ---: |
| Fit 8 × 768 | 77.25 µs | 90.38 µs |
| Fit 32 × 768 | 638.36 µs | 681.88 µs |
| Score against 8 cached passages | 6.00 µs | 6.13 µs |
| Reserve a step | 0.54 µs | 0.63 µs |
| Route 64 pairs at budget 192 | 26.17 µs | 28.58 µs |
| Select from 5 passages | 0.58 µs | 0.63 µs |

[Raw timings](benchmarks/latency.json) · [Reproduce the study](benchmarks/README.md) · [Limits and security](SECURITY.md)

## Tiếng Việt

EvidRoute giúp chọn đoạn văn cho RAG, kiểm tra trích dẫn, chặn vòng lặp và phân bổ ngân sách giữa hai mô hình. Chạy `python examples/agent.py` sau khi cài đặt để xem ví dụ về giá vé. Nếu trích dẫn sửa giá từ 200.000 thành 20.000 đồng, chương trình trả về “Không đủ bằng chứng.”

Bản 0.2 giữ nguyên vị trí đáp án của 80/80 câu đã dùng khi phát triển và giảm 84,36% token phần văn bản. Với 294 câu bổ sung từ cùng các bài viết, kết quả là 284/294 và 83,80%. Khi áp dụng cho dữ liệu mới, hãy dùng `calibrate_gap` trên tập hiệu chỉnh riêng rồi đo lại trên các câu chưa dùng để chọn ngưỡng.

## Development

```sh
cargo test --locked
cargo clippy --locked --all-targets --features pyo3 -- -D warnings
python -m pip install pytest numpy
python -m pytest -q
```

Install the wheel again after editing Rust or Python. Rust users can depend on this repository directly. The [core modules](src/lib.rs) build without Python by default.

MIT © 2026 Lâm Thành Nhân. [Dependency notices](THIRD_PARTY.txt). External datasets and model weights retain their respective licenses.
