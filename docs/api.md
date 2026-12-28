# EvidRoute Python guide

[Quickstart](../README.md) · [Tiếng Việt](#tiếng-việt) · [Limits](../SECURITY.md)

## Select two sources

Use this opt-in policy when an English question needs two documents. Pass exactly five authorized notes with distinct titles. Keep the result in the original candidate order.

```python
from evidroute import pin_pair, select_pair

notes = [
    "Grace Hopper\nGrace Hopper was born in New York City.",
    "New York City\nNew York City is in New York State.",
    "Sydney\nSydney is in Australia.",
    "Pizza\nItalian dish.",
    "Nepal\nHimalayas.",
]
decision = select_pair("Which state contains the birthplace of Grace Hopper?", notes)
assert decision.indices == (0, 1)
question = "Which state contains the birthplace of Grace Hopper?"
strict = select_pair(question, notes, partial_alpha=0.025)
assert strict.indices == (0, 1)
missing = [*notes[1:], "London\nThe capital of England."]
assert select_pair(question, missing).abstain

# Optional lifecycle check for applications that refetch their results.
plan = pin_pair(question, notes)
assert plan.resolve(question, notes[::-1]).indices == (3, 4)
assert plan.resolve(question, notes[1:]).abstain
assert select_pair("Which physicist received the Nobel Prize in 1921?", notes).abstain
```

`select_pair` scores only the five notes in this call. It uses no stored source fingerprints or previous retrievals. The stricter `partial_alpha=0.025` setting discards more valid pairs. Compare [recall and refusal at each cutoff](../benchmarks/RESULTS.md#one-missing-source) before deployment.

Stop before calling your generator if `decision.abstain` is true. Otherwise `decision.indices` contains two zero-based positions. Verify the resulting claims against those notes. A link between titles can be incidental.

`pin_pair` makes its own selection from the original five notes. Treat the plan as private request state. After refetching or reranking, pass zero to five currently authorized notes to `resolve`. Indices refer to this new list. Reordering is fine. A change to either selected title or body, even whitespace, blocks release. A changed question raises `ValueError`. A rejected plan stays rejected. A plan cannot recover evidence already absent at initial retrieval.

Each of the ten candidate pairs receives a score. Compare the maximum against 1,000 calibration maxima for each scenario, using `p = (1 + count(null >= best)) / 1001`. Reject ties, no content-word overlap, `p_value > alpha` (both sources absent) or `partial_p_value > partial_alpha` (one absent). The defaults `alpha=0.015` and `partial_alpha=0.076` reflect the validation trade-off. Lowering `partial_alpha` makes direct selection stricter and can reduce recall substantially. P-values do not estimate answer correctness. See the [training protocol](../benchmarks/README.md#two-source-text-selector).

## Reuse a query matrix

```python
from array import array
from evidroute import Evidence, prepare_queries

matrix = memoryview(array("d", [1, 0, 0, 1])).cast("B").cast("d", (2, 2))
queries = prepare_queries(matrix)
for docs in ([[1., 0.]], [[0., 1.]]):
    space = Evidence(docs)
    assert space.score_batch(queries) == space.score_batch(matrix)
    scores = space.score_matrix(queries)
    assert scores.readonly and scores.shape == (2, 3)
    assert scores[0, 2] == 0
```

Use `score_batch(matrix)` directly for a single pass. To evaluate multiple corpora against the same queries, `prepare_queries` copies and normalizes the inputs once. It accepts native float32 or float64, up to 65,536 rows, 8,192 columns and 8,388,608 elements. A prepared batch retains normalized float64 data until released. Later changes to the original array have no effect. Every call recomputes the projections.

Use `score_matrix(queries)` to skip allocating Python tuples for every row. The returned read-only buffer has three native float64 columns in input order. Column 0 is the relative residual, column 1 is the nearest signed cosine and column 2 is the zero-based document index. The index fits exactly in float64 because the source limit is 128. Use `int(scores[i, 2])` for indexing. With NumPy, `np.asarray(scores)` views the buffer without a second copy. The buffer owns its storage after the prepared queries are released. It contains scores and indices, so handle it as private application data.

For matrices at least 128 columns wide with no more than 1/32 nonzero coordinates in **each** normalized row, preparation also records active coordinates. On well-conditioned spaces, the first sparse call to `score_matrix` builds a feature-major copy of the current documents (8 bytes per coefficient). The cache belongs to that space. It contains no past selections. Near-span inputs still use the full row for a stable residual. Dense batches and rank-deficient spaces use the regular kernel.

## Calibrate abstention

```python
from evidroute import Evidence, ConformalGuard

space = Evidence([[1., 0., 0.], [0., 1., 0.]])
null = [space.score([i / 100., 0., 1.]) for i in range(40)]
guard = ConformalGuard(null, alpha=0.05)
assert guard.check(space, [0., 0., 1.]).source is None
assert guard.check(space, [1., 0., 0.]).source == 0
```

This toy example illustrates the mechanics. For real calibration, generate independent unsupported query and candidate pairs with the same encoder, candidate count, retrieval policy and scoring settings you will deploy. If pools vary per request, fit each example on its own retrieved vectors. Keep calibration separate from threshold tuning and evaluation.

For a unit query, let `r` be the residual norm and `s` the maximum signed cosine. Projected energy is `E = (1 − r)(1 + r)`. Treat **no evidence** as the null. Large `s` is nonconforming under that null. Given `n` unsupported calibration scores, compute

```text
p = (1 + count(s_i >= s)) / (n + 1)
k = floor(alpha * (n + 1))
```

Release only if `p <= alpha`, `s > 0` and `E` strictly exceeds the kth largest calibration energy. For k = 0 nothing is released. At 0.05 the minimum calibration size allowing a release is 19. Equal energies at the cutoff block the call. If every calibration span covers the whole space, the energy floor may reach one.

Under exchangeability of the unsupported calibration and future unsupported scores with a fixed scoring rule, the rank of the new score among n+1 values is uniform with random tie breaking. Counting ties against release makes this p-value conservative. At most k ranks pass, so the marginal false release probability is at most k/(n+1). Extra checks can only reduce it. Distribution shift, adaptive attempts, incorrect labels and reusing calibration data to tune the score can invalidate that interpretation. The bound does not apply separately to each query, each returned citation or factual correctness. A p-value is not a posterior probability.

A negative decision has `state="NoEvidence"`, `abstain=True` and `source=None`. On support, `source` is the nearest candidate index, which can still be irrelevant. Require explicit authorization and verify the returned content.

## Parallel scoring

`space.score_batch(matrix)` accepts a native float32 or float64 buffer with up to 65,536 rows and 64 MiB of input. It snapshots the matrix before releasing the GIL, runs independent queries on Rayon and returns ordered `(residual, cosine, nearest)` triples. Invalid rows reject the batch. The fitted basis remains limited to 128 source vectors. Configure `RAYON_NUM_THREADS` before the first call.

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

On the 80 development questions, the initial top five missed a source ranked 12th. On this same split, forwarding all hybrid candidate paragraphs used 19,347 tokens, saving 78.98%. Extracting relevant sentences raised savings to **84.36%**. In 57 cases the complete annotated paragraph survived. In the other 23 a verbatim excerpt contained the entire answer span.

In a separate missing-source experiment, thresholding `ranking.support(candidate_ids)` rejected **74/80** negative sets and accepted **71/80** positive sets. The cosine baseline scored 67/80 and 56/80 respectively. Calibrate on your own positive and negative sets. The gate is optional and was evaluated separately from extraction. [Methods, limitations and raw counts](../benchmarks/README.md#hybrid-excerpt-audit).

## Run locally

Use CPython 3.10+, a current stable Rust toolchain, Git and a native linker. Build from this repository. The commands below install the local checkout.

```sh
git clone https://github.com/nhanlt2007/evidroute.git
cd evidroute
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/agent.py
```

The [offline example](../examples/agent.py) chooses between two models, checks an altered Vietnamese fare, then stops at the budget limit. Its input vectors and offers are illustrative.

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
- **Numerics.** The default relative cutoff changed from `1e-10` to `1e-6` in 0.3.0. Set `Evidence(rows, rtol=1e-10)` to request the older cutoff. Nearly dependent directions can amplify roundoff. The fast path rescales inputs if the squared norm overflows or underflows. Four-lane SIMD dot products handle the remaining elements with a scalar tail. The thin, uncentered SVD drops singular values at or below `σ₁ × max(rtol, max(d,n) × ε)`. `rank` caps the remaining basis size. `retained` measures squared singular-value energy.
- **Abstention.** In a controlled missing-source test, projection alone still accepted **12 of 80** negative sets. Cosine alone had better balanced accuracy. Use labeled validation before setting thresholds. Neither signal establishes factual entailment.
- **Verbatim mode.** `verify_quotes` returns the original complete units, in order, only if every supplied index and quote matches after Unicode NFC normalization. Empty or mismatched answers return `None`. Display only the returned units. A faithful quote can still be irrelevant or come from an incorrect source.

If your model returns only zero-based IDs, resolve them against the exact sequence shown in the prompt. Duplicate, invalid and empty selections block the whole response.

```python
from evidroute import resolve_citations

units = ["Day ticket: 30,000 VND.", "Monthly pass: 200,000 VND."]
assert resolve_citations(units, [1]) == (units[1],)
assert resolve_citations(units, [1, -1]) is None
```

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

The fractional relaxation supplies an upper bound. Exact 0/1 dynamic programming chooses executable upgrades from the cheapest feasible baseline. The budget is shared across requests. The deadline applies per offer and excludes queueing. Infeasible plans and oversized tables raise `ValueError`. [Tests](../tests/test_routing.py) compare the solver to exhaustive enumeration on 500 seeded batches.

## Tiếng Việt

EvidRoute giúp chọn đoạn văn cho RAG, kiểm tra trích dẫn, chặn vòng lặp và phân bổ ngân sách giữa hai mô hình. Chạy `python examples/agent.py` sau khi cài đặt để xem ví dụ về giá vé. Nếu trích dẫn sửa giá từ 200.000 thành 20.000 đồng, chương trình trả về “Không đủ bằng chứng.”

EvidRoute giữ nguyên vị trí đáp án của 80/80 câu đã dùng khi phát triển và giảm 84,36% token phần văn bản. Với 294 câu bổ sung từ cùng các bài viết, kết quả là 284/294 và 83,80%. Khi áp dụng cho dữ liệu mới, hãy dùng `calibrate_gap` trên tập hiệu chỉnh riêng rồi đo lại trên các câu chưa dùng để chọn ngưỡng.
