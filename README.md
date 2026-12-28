# EvidRoute

<img src="docs/header.svg" width="100%" alt="EvidRoute — local RAG checks and routing for Python, powered by Rust">

[![PyPI — unpublished](https://img.shields.io/badge/PyPI-unpublished-67594f?style=flat-square)](#5-line-quickstart)
[![License — MIT](https://img.shields.io/badge/license-MIT-b45531?style=flat-square)](LICENSE)
[![CI Build](https://img.shields.io/github/actions/workflow/status/nhanlt2007/evidroute/ci.yml?branch=main&label=CI%20Build&style=flat-square)](https://github.com/nhanlt2007/evidroute/actions/workflows/ci.yml)
[![Zero Python runtime dependencies](https://img.shields.io/badge/Python%20runtime%20dependencies-0-416449?style=flat-square)](pyproject.toml)

**Should your agent answer at all?** EvidRoute checks the evidence before you pay for generation, rejects altered quotes without a second LLM and routes calls under a shared budget.

[Run the demo](#5-line-quickstart) · [Benchmark report](benchmarks/RESULTS.md) · [Python API](docs/api.md) · [Integrations](docs/integrations.md) · [Tiếng Việt](docs/api.md#tiếng-việt)

## The problem vs. EvidRoute

A two-hop question needs two sources. Your retriever found one strong match and four plausible distractions. **Should the agent answer?**

[`select_pair`](docs/api.md#select-two-sources) compares all ten pairs of English notes, checks how much each contributes and returns two indices or an empty selection. It needs only the question and the five current notes. It stores no retrieval history.

### What happens when one source goes missing?

We replayed **7,067 HotpotQA questions** across four previously published slices outside training, calibration and validation. Each question contributes two missing-source trials, one per removed title. Each trial keeps the other title and four distractors. Recall counts recovered titles when both are present, including every abstention in the denominator.

| EvidRoute 1.6 · policy | Refused with one missing | Recall with both present |
| :-- | --: | --: |
| Trees · default | 13,238/14,134 · **93.66%** | 13,032/14,134 · **92.20%** |
| Trees · strict | 13,882/14,134 · **98.22%** | 11,110/14,134 · **78.60%** |
| MiniLM + trees · default | 13,454/14,134 · **95.19%** | 13,012/14,134 · **92.06%** |
| MiniLM + trees · strict | 13,881/14,134 · **98.21%** | 11,540/14,134 · **81.65%** |

The [optional local verifier](models/README.md) reads the question and both candidate passages together. On this replay it refused 216 more partial pools at the default setting while recovering 20 fewer titles on complete pools. In strict mode it recovered 430 additional titles and refused one fewer partial pool. Neither mode meets both targets at once.

Over all semantic cutoffs, the best refusal with recall above 90% was **96.36%**. The best recall with refusal above 98% was **82.96%**. These two retrospective bounds are from different thresholds. [Semantic replay](benchmarks/semantic.json) · [Tree replay](benchmarks/pooled.json) · [Protocol](benchmarks/README.md#semantic-pair-verifier)

### Same 120 development questions, different policies

| Policy | Refused without sources | Released with sources | Citation precision | Citation recall | Median |
| :-- | --: | --: | --: | --: | --: |
| RAG · all five | 0/120 | 120/120 | 20.00% | 100.00% | 4.208 µs |
| BGE · top two | 0/120 | 120/120 | 44.38% | 88.75% | 139.48 ms |
| BGE + null calibration | 113/120 | 82/120 | 83.15% | 61.67% | 139.51 ms |
| EvidRoute · geometry | 118/120 | 21/120 | 76.09% | 14.58% | 35.000 µs |
| **EvidRoute · text pairs** | **120/120** | **111/120** | **98.65%** | **91.25%** | **6.35 ms** |

These are title-selection metrics. The 120 questions helped tune the text policy. Recall was 91.10% over 5,357 validation questions and 90.38% on the 400-question diagnostic slice. Embedding methods use cached E5 vectors. BGE includes inference. The text policy processes full English passages. Verify answer correctness separately.

### Batch geometry on macOS arm64

[`score_matrix`](docs/api.md#reuse-a-query-matrix) returns a read-only matrix of residuals, cosines and nearest indices. For 1,024 prepared float64 queries of dimension 768, the table gives median times in microseconds.

| Sources | Rust | Direct NumPy | NumPy QR | Direct / Rust | QR / Rust |
| :-- | --: | --: | --: | --: | --: |
| 5 | 60.771 | 2,000.417 | 485.479 | **32.92×** | 7.99× |
| 32 | 194.021 | 2,070.417 | 255.312 | **10.67×** | 1.32× |

These are geometry timings with eight Rayon threads and single-thread BLAS settings. Both sides reuse normalized queries. On the original [32-source single-pass benchmark](benchmarks/RESULTS.md#batch-scoring), including input normalization and tuple output, Rust took 707.062 µs, direct NumPy took 2,960.521 µs and NumPy QR took 523.438 µs. Text selection runs separately.

For [sparse queries](benchmarks/RESULTS.md#prepared-sparse-queries) with 16 active coordinates out of 8,192, Rust was 26.67× and 34.14× faster than dense NumPy QR for five and 32 sources. Against NumPy QR gathering only active coordinates, the gains were **4.21× and 7.53×**. These timings exclude query preparation and first use of the document cache.

For a simpler task, skip the judge entirely. In a [paired exact-quote test](benchmarks/judge.json), local Qwen3.5-9B over HTTP and in-process Python equality each got **48/48** correct. Median latency was **119.59 ms** and **0.46 µs** respectively. Both had zero external API charges. Local compute still costs money.

## 5-line quickstart

Install with CPython 3.10+, Git, stable Rust and a native linker. The source is on GitHub. PyPI publishing is disabled.

```sh
python -m pip install "git+https://github.com/nhanlt2007/evidroute.git"
```

```python
from evidroute.demo import POLICY, SPACE, embed
for query in ("Day ticket price?", "Weekend ferry timetable?"):
    decision = POLICY.check(SPACE, embed(query))
    print(query, decision.state, decision.source)
    # Supported 0 for the ticket, NoEvidence None for the ferry
```

The [demo](python/evidroute/demo.py) uses three public notes and a toy word encoder. From a checkout, run `python examples/quickstart_demo.py` or [launch Gradio](docs/integrations.md#interactive-demo). For real queries, [calibrate with your own unsupported examples](docs/api.md#calibrate-abstention).

## How it works (math → code)

```text
authorized notes + your embeddings
              |
       Evidence.score  <---  unsupported calibration examples
              |
       ConformalGuard  ----> NoEvidence (no citation, no model call)
              |
         Supported
              |
       route + Guard   ----> retry or stop
              |
         your model
              |
        verify_quotes  ----> original source text or abstain
```

- **Two-source selection.** For questions that need two sources, call `select_pair` on five titled notes before generation. It scores complementary evidence and can return an empty selection. [Try the example](docs/api.md#select-two-sources).
- **Projection and abstention.** The Rust core checks energy inside the evidence span and the signed nearest cosine. At α = 0.05, release requires an unusually strong match relative to unsupported calibration examples. The statistical bound relies on exchangeability.
- **Trajectory monitoring.** A Kalman filter smooths noisy observations. A separate cycle check and hard spending limit can stop a repeated action.
- **Budgeted routing.** A convex relaxation bounds achievable quality. Dynamic programming then assigns one of two model offers per request under the budget and deadlines.

**Vietnamese RAG.** On 294 additional XQuAD questions, [hybrid extraction](benchmarks/README.md#hybrid-excerpt-audit) saved 83.80% of passage tokens and retained 284 answer spans. Separately, the [compact Qwen policy](benchmarks/README.md#source-selection-under-missing-evidence) refused 8/8 unsupported questions and returned the required sources and anchors for 14/16 supported questions, saving 80.94% of source tokens. Both experiments exclude instructions and output. The compact policy was tuned on that challenge.

## Security & red teaming challenge

The installed core runs locally with no telemetry or network client. Optional SDK adapters dispatch through your client only after support passes. Authorize each source, quote only returned units, and check tool permissions independently. A high similarity score cannot prove truth or detect every prompt injection.

Can an invented instruction or changed qualifier make a wrong citation pass? Try it offline. Include the expected decision, observed decision and package version in a minimal test. Use [private reporting](SECURITY.md#reporting) for sensitive findings.

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Third-party notices](THIRD_PARTY.txt) · MIT © 2026 Lâm Thành Nhân
