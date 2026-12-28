# EvidRoute

<img src="docs/header.svg" width="100%" alt="EvidRoute — local RAG checks and routing for Python, powered by Rust">

[![PyPI version](https://img.shields.io/pypi/v/evidroute.svg?style=flat-square&color=c7562e&label=PyPI&labelColor=352e2a)](https://pypi.org/project/evidroute/)
[![Monthly PyPI downloads](https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fimg.shields.io%2Fpypi%2Fdm%2Fevidroute.svg&query=concat%28substring-before%28concat%28substring-after%28%2F%2F*%5Blocal-name%28%29%3D%22title%22%5D%2C%22%3A%20%22%29%2C%22package%20not%20found%22%29%2C%22package%20not%20found%22%29%2Csubstring%28%22pending%22%2C1%2C7*contains%28%2F%2F*%5Blocal-name%28%29%3D%22title%22%5D%2C%22package%20not%20found%22%29%29%29&label=PyPI%20downloads&style=flat-square&color=496b57&labelColor=352e2a)](https://pypistats.org/packages/evidroute)
[![GitHub release downloads](https://img.shields.io/github/downloads/nhanlt2007/evidroute/total?label=GitHub%20downloads&style=flat-square&labelColor=352e2a&color=496b57)](https://github.com/nhanlt2007/evidroute/releases)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-67594f?style=flat-square&labelColor=352e2a)](https://pypi.org/project/evidroute/#files)
[![CI](https://img.shields.io/github/actions/workflow/status/nhanlt2007/evidroute/ci.yml?branch=main&style=flat-square&label=CI&labelColor=352e2a)](https://github.com/nhanlt2007/evidroute/actions/workflows/ci.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-8f563d?style=flat-square&labelColor=352e2a)](LICENSE)

**Should your agent answer at all?** EvidRoute checks the available sources before you pay for generation. It can abstain when evidence is missing, flag altered quotes and route requests under a shared budget.

[Quickstart](#5-line-quickstart) · [Benchmarks](benchmarks/RESULTS.md) · [Python API](docs/api.md) · [Integrations](docs/integrations.md) · [v1.7.0 release](https://github.com/nhanlt2007/evidroute/releases/tag/v1.7.0) · [Tiếng Việt](docs/api.md#tiếng-việt)

## Install

```sh
pip install evidroute
```

The base package runs locally on **CPython 3.10+** with no required Python runtime dependencies. [Prebuilt wheels](https://pypi.org/project/evidroute/#files) cover Linux x86-64, Windows x86-64 and Apple silicon. Building from source requires stable Rust and a native linker.

<details>
<summary>Pin a version or enable the optional semantic verifier</summary>

To reproduce the v1.7.0 examples, pin the package in your environment.

```sh
python -m pip install "evidroute==1.7.0"
```

For the English two-source verifier, use Python 3.12 and install the extra dependencies.

```sh
python -m pip install "evidroute[semantic]==1.7.0"
```

Follow the [model setup guide](https://github.com/nhanlt2007/evidroute/blob/v1.7.0/models/README.md) to get the matching adapter and base model. The example below needs only the base package.

</details>

## 5-line quickstart

The bundled demo knows the ticket price. Ask about a ferry and it abstains without citing a source.

```python
from evidroute.demo import POLICY, SPACE, embed

for query in ("Day ticket price?", "Weekend ferry timetable?"):
    decision = POLICY.check(SPACE, embed(query))
    print(query, decision.state, decision.source)
```

```text
Day ticket price? Supported 0
Weekend ferry timetable? NoEvidence None
```

The [demo](python/evidroute/demo.py) uses three notes and a toy encoder. For your own retrieval pipeline, [calibrate on unsupported queries](docs/api.md#calibrate-abstention). From a checkout, you can also [launch the interactive demo](docs/integrations.md#interactive-demo).

## The problem vs. EvidRoute

A two-hop question needs two sources. Your retriever found one strong match and four plausible distractions. **Should the agent answer?**

[`select_pair`](docs/api.md#select-two-sources) compares all ten pairs of English notes, checks how much each contributes and returns two indices or an empty selection. It needs only the question and the five current notes. It stores no retrieval history.

### What happens when one source goes missing?

We replayed **7,067 HotpotQA questions** across four previously published slices outside training, calibration and validation. Each question contributes two missing-source trials, one per removed title. Each trial keeps the other title and four distractors. Recall counts recovered titles when both are present, including every abstention in the denominator.

| EvidRoute 1.7 · policy | Refused with one missing | Recall with both present |
| :-- | --: | --: |
| Trees · default | 13,238/14,134 · **93.66%** | 13,032/14,134 · **92.20%** |
| Trees · strict | 13,882/14,134 · **98.22%** | 11,110/14,134 · **78.60%** |
| MiniLM + trees · default | 13,503/14,134 · **95.54%** | 12,981/14,134 · **91.84%** |
| MiniLM + trees · strict | 13,876/14,134 · **98.17%** | 11,510/14,134 · **81.43%** |

The [optional local verifier](models/README.md) reads the question and both shortlisted passages together. We trained it to rank a complete pair above a plausible pair with one source missing. The previous adapter used 160 tokens per pair. The new one uses 256. [Single-request latency](benchmarks/semantic_latency.json) includes tokenization and inference.

Compared with [1.6](https://github.com/nhanlt2007/evidroute/blob/1600e83/benchmarks/semantic.json), the new default rejected 49 more partial pools and recovered 31 fewer titles. Strict mode rejected five fewer partial pools and recovered 30 fewer titles.

Over all semantic cutoffs, the best refusal with recall above 90% was **96.34%**. The best recall with refusal above 98% was **82.65%**. These retrospective bounds use different thresholds. No cutoff met both targets in this replay. [Semantic replay](benchmarks/semantic.json) · [Tree replay](benchmarks/pooled.json) · [Protocol](benchmarks/README.md#semantic-pair-verifier)

### Same 120 development questions, different policies

| Policy | Refused without sources | Released with sources | Citation precision | Citation recall | Median |
| :-- | --: | --: | --: | --: | --: |
| RAG · all five | 0/120 | 120/120 | 20.00% | 100.00% | 4.375 µs |
| BGE · top two | 0/120 | 120/120 | 44.38% | 88.75% | 148.88 ms |
| BGE + null calibration | 113/120 | 82/120 | 83.15% | 61.67% | 148.90 ms |
| EvidRoute · geometry | 118/120 | 21/120 | 76.09% | 14.58% | 36.542 µs |
| **EvidRoute · text pairs** | **120/120** | **111/120** | **98.65%** | **91.25%** | **6.35 ms** |

These are title-selection metrics. The 120 questions helped tune the text policy. Recall was 91.10% over 5,357 validation questions and 90.38% on the 400-question diagnostic slice. Embedding methods use cached E5 vectors. BGE includes inference. The text policy processes full English passages. Verify answer correctness separately.

### Batch geometry on macOS arm64

[`score_matrix`](docs/api.md#reuse-a-query-matrix) returns a read-only matrix of residuals, cosines and nearest indices. For 1,024 prepared float64 queries of dimension 768, the table gives median times in microseconds.

| Sources | Rust | Direct NumPy | NumPy QR | Direct / Rust | QR / Rust |
| :-- | --: | --: | --: | --: | --: |
| 5 | 57.959 | 1,867.124 | 436.500 | 32.21× | **7.53×** |
| 32 | 216.312 | 1,806.750 | 248.646 | 8.35× | **1.15×** |

The original setup uses eight Rayon threads and single-thread BLAS settings. Both sides reuse normalized queries. The [equal-thread-limit run](benchmarks/dense.json) includes six batch sizes. The original [32-source single-pass benchmark](benchmarks/RESULTS.md#batch-scoring), including normalization and tuple output, took 625.105 µs in Rust and 494.792 µs with NumPy QR. These times exclude text selection.

With both thread limits set to eight, the [nine-round check](benchmarks/dense_repeats.json) measured the following speedups over NumPy QR. The 20× result was confined to four queries with five sources, where Python call overhead matters.

| Queries | 5 sources · median (range) | 32 sources · median (range) |
| --: | --: | --: |
| 4 | 20.25× (19.99–22.86×) | 6.24× (6.10–7.01×) |
| 1,024 | 7.77× (6.94–8.75×) | 1.11× (1.08–1.16×) |

[Separate sparse measurements](benchmarks/RESULTS.md#prepared-sparse-queries) use only 16 active coordinates per row. Their speedups do not apply to dense inputs.

For a simpler task, skip the judge entirely. In a [paired exact-quote test](benchmarks/judge.json), local Qwen3.5-9B over HTTP and in-process Python equality each got **48/48** correct. Median latency was **119.59 ms** and **0.46 µs** respectively. Both had zero external API charges. Local compute still costs money.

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
