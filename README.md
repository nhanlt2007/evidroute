# EvidRoute

<img src="docs/header.svg" width="100%" alt="EvidRoute — local RAG checks and routing for Python, powered by Rust">

[![PyPI — unpublished](https://img.shields.io/badge/PyPI-unpublished-67594f?style=flat-square)](#5-line-quickstart)
[![License — MIT](https://img.shields.io/badge/license-MIT-b45531?style=flat-square)](LICENSE)
[![CI Build](https://img.shields.io/github/actions/workflow/status/nhanlt2007/evidroute/ci.yml?branch=main&label=CI%20Build&style=flat-square)](https://github.com/nhanlt2007/evidroute/actions/workflows/ci.yml)
[![Zero Python runtime dependencies](https://img.shields.io/badge/Python%20runtime%20dependencies-0-416449?style=flat-square)](pyproject.toml)

Skip the LLM judge for exact quotes and score a query against eight cached embeddings in **2.54 µs** with EvidRoute’s local Rust core.
On 294 Vietnamese XQuAD questions, selecting excerpts cut **83.8% of retrieved text tokens** versus sending five passages and kept **284 of 294** annotated answer spans.

## The problem vs. EvidRoute

An agent changes “14 days” to “30 days” in a quote. Do you need another model to catch it?

| Exact quote check | LLM-as-a-Judge · local Qwen3.5-9B | EvidRoute · `verify_quotes` |
| :--- | :--- | :--- |
| Latency · median / p95 | 119.59 / 124.56 ms | **0.46 / 0.88 µs** |
| Cost per 1M checks · external API fees | $0 · local inference | $0 · no inference |
| Data privacy | Prompt sent to a local model server | Source and quote stay in process |
| Determinism | 24/24 repeats agreed at temperature 0 | 24/24 repeats agreed by Unicode NFC equality |
| Correct decisions | 48/48 | 48/48 |

[Paired test](benchmarks/judge.json) · 12 English and Vietnamese quotes, 12 one-digit edits, two passes. Qwen timing includes loopback HTTP. The Python quote check compares entire strings. Both columns exclude hardware and electricity.

[Cached scoring](benchmarks/compare.json) · With eight 768-dimensional vectors on macOS arm64, the Rust scorer took **2.54 µs** per NumPy array versus **5.08 µs** for NumPy, and **4.83 µs** per list versus **14.63 µs** for NumPy. These medians exclude fitting and embedding.

[Retrieval audit](benchmarks/audit.json) · **341,365 → 55,312** passage tokens on additional questions from the development articles. Instructions, output and total API spend were outside the study. [Reproduce all measurements](benchmarks/README.md).

## 5-line quickstart

Install from GitHub with CPython 3.10+, Git, stable Rust and a native linker. EvidRoute has no PyPI release.

```sh
python -m pip install "git+https://github.com/nhanlt2007/evidroute.git"
```

```python
from evidroute import verify_quotes
sources = ["Returns are accepted within 14 days."]
claims = [(0, "Returns are accepted within 30 days.")]
checked = verify_quotes(sources, claims)
print(checked[0] if checked else "Abstain")  # Abstain
```

Change `30` to `14` to return the original source. In your agent, pass only authorized sources in prompt order and display only verified text.

## How it works (math → code)

```text
Authorized passages + your scores
          |
          v
  PassageIndex / select ----> Evidence.score ----> abstain on weak support
                                    |
                              accepted context
                                    v
  Model offers + budget -------> route
                                    |
  Step history + signal -----> Guard.reserve ----> retry or stop
                                    |
                                 continue
                                    v
                             Your model call
                                    |
                                    v
                    verify_quotes / resolve_citations
                             |              |
                        source text      abstain
```

- **Orthogonal projection** · [`Evidence`](docs/api.md#check-alignment-and-quoted-answers) measures how much of a normalized claim falls outside the evidence span. A reversed vector can have zero residual, so check its signed cosine too.
- **Kalman filtering** · [`Guard`](docs/api.md#stop-loops-before-spending) smooths noisy step signals and tracks uncertainty. Repeated actions, step limits and remaining budget can stop a call before it runs.
- **Convex routing** · [`route`](docs/api.md#allocate-a-shared-budget) uses a fractional relaxation to bound possible quality. Exact dynamic programming then picks one of two eligible models per request under a shared budget and per-request deadlines.

[Run the agent example](examples/agent.py) · [Python guide](docs/api.md) · [Tiếng Việt](docs/api.md#tiếng-việt) · [Changes in 0.3.0](CHANGELOG.md)

## Security & red teaming challenge

**100% local execution.** The installed library sends no data over the network and collects no telemetry. You control retrieval, embedding, model calls and tool permissions. The optional Qwen benchmark requires explicit opt-in.

On the [Vietnamese source-selection challenge](benchmarks/README.md#source-selection-under-missing-evidence), the compact Qwen policy abstained on **8/8 unsupported questions**, up from 6/8. It returned the expected citations and anchors for **14/16 answerable questions** and declined two. These are development results. A valid quote can still answer the wrong question. Authorize sources before retrieval and check relevance separately.

**Can a synthetic prompt injection make your pipeline accept an irrelevant quote?** Try it offline with invented data. Share a minimal regression test with the expected decision, observed decision and package version. Use [private reporting](SECURITY.md#reporting) for security findings and the [contribution guide](CONTRIBUTING.md) for ordinary test cases.

MIT © 2026 Lâm Thành Nhân · [Third-party notices](THIRD_PARTY.txt)
