# EvidRoute

<img src="docs/header.svg" width="100%" alt="EvidRoute — local RAG checks and routing for Python, powered by Rust">

[![PyPI — unpublished](https://img.shields.io/badge/PyPI-unpublished-67594f?style=flat-square)](#5-line-quickstart)
[![License — MIT](https://img.shields.io/badge/license-MIT-b45531?style=flat-square)](LICENSE)
[![CI Build](https://img.shields.io/github/actions/workflow/status/nhanlt2007/evidroute/ci.yml?branch=main&label=CI%20Build&style=flat-square)](https://github.com/nhanlt2007/evidroute/actions/workflows/ci.yml)
[![Zero Python runtime dependencies](https://img.shields.io/badge/Python%20runtime%20dependencies-0-416449?style=flat-square)](pyproject.toml)

**Should your agent answer at all?** EvidRoute checks the evidence before you pay for generation, rejects altered quotes without a second LLM and routes calls under a shared budget.

[Run the demo](#5-line-quickstart) · [Benchmark report](benchmarks/RESULTS.md) · [Python API](docs/api.md) · [Integrations](docs/integrations.md) · [Tiếng Việt](docs/api.md#tiếng-việt)

## The problem vs. EvidRoute

A retriever can always give you its nearest match. What happens when **both** documents needed to answer a question are missing?

EvidRoute 1.1 adds [`select_pair`](docs/api.md#select-two-sources), a local text ranker for two-hop English questions. On **2,000 held-out HotpotQA questions**, it recovered **3,764 of 4,000** required titles and refused **1,973 of 2,000** paired requests with both sources removed. It sent **84.00% fewer passage tokens** across the two pools.

### Same 120 questions, different policies

| Policy | Refused without sources | Released with sources | Citation precision | Citation recall | Median |
| :-- | --: | --: | --: | --: | --: |
| RAG · all five | 0/120 | 120/120 | 20.00% | 100.00% | 4.33 µs |
| BGE · top two | 0/120 | 120/120 | 44.38% | 88.75% | 138.72 ms |
| BGE + null calibration | 113/120 | 82/120 | 83.15% | 61.67% | 138.75 ms |
| EvidRoute · geometry | 118/120 | 21/120 | 76.09% | 14.58% | 34.08 µs |
| **EvidRoute · text pairs** | **118/120** | **114/120** | **96.12%** | **92.92%** | **970.17 µs** |

**Scope matters.** The 120 questions helped tune the text policy. On all 5,357 validation questions, recall was 91.47% and refusal was 98.36%. A 400-question slice reached 97.75% refusal. These are title-selection metrics on five-candidate pools. Answer correctness remains untested.

**What if only one source is missing?** On a further 2,000 questions after freezing the final code, recall was 92.98% with both titles present. Refusal reached 98.55% with both absent and **88.55% with just one missing**. Check each hop before relying on a selected pair.

[Protocol and counters](benchmarks/README.md#two-source-text-selector) · Embedding methods use cached E5 vectors. BGE includes inference. The text policy parses full passages and scores ten candidate pairs. Existing `ConformalGuard` users keep the original geometry behavior.

**Batch geometry on macOS arm64.** [1,024 queries against 32 cached vectors](benchmarks/RESULTS.md#batch-scoring) took 823.21 µs in Rust, 3,063.92 µs in vectorized NumPy and 491.29 µs in NumPy with a cached QR transform. Rust achieved **3.72×** over the direct vectorized baseline. Optimized NumPy was fastest.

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
