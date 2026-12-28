# Security and operational limits

EvidRoute runs in the caller's process. The runtime has no network client, credential handling, telemetry or model downloads. Optional benchmark preparation uses pinned local model files. Only the explicitly requested `--local-qwen` studies send test data over loopback HTTP to a separate service. Verify that service and its logging settings first. Installing build tools and downloading benchmark assets are separate steps.

- Authenticate and authorize access to sources before retrieval. Use separate indices per access scope. A ranking is bound to its index instance to catch ordering mistakes. That check cannot enforce user permissions. Restrict quotes and citation IDs to the selected, authorized set in the exact prompt order. Preserve source IDs for display. Treat returned text as untrusted data and escape it for your UI.
- Require a separate policy for tool access and human approval for sensitive actions. Embedding similarity cannot detect all false claims, prompt injection, stale content or missing evidence. A quote check establishes text equality only.
- Use a single owner per guard. Only dispatch after `continue`. Reserve an upper bound on actual cost and enforce provider limits independently. An in-memory guard does not persist across restarts or coordinate processes. Missing or inaccurate telemetry can undermine its decisions.
- Reject oversized payloads before decoding, limit concurrency and set timeouts in the host. PyO3 converts Python objects before Rust validation. Native extensions run in process. Use the documented Python API and plain data, never untrusted Python objects.
- Treat invalid inputs and infeasible plans as blocked actions. Avoid fallbacks that silently increase the budget or bypass a failed check.

| Operation | Limit |
| --- | --- |
| Text pair selection | 5 distinct titled notes up to 16,384 characters each, question up to 4,096 characters |
| Evidence | 1–128 finite nonzero vectors, dimensions 1–8192 |
| Context selection | 1–4096 positive token counts and finite scores per query |
| Quotes | 4096 source units, 128 claims, 16,384 characters per checked unit |
| Guard | 256 UTF-8 bytes per key, 2–10 repetitions, up to 80 stored keys |
| Routing | 1–4096 pairs, 8 million DP cells after cost scaling |

Use nonnegative integer costs in one unit. Costs and budgets fit in unsigned 64-bit integers. Guard budgets and step caps must be positive. Guard process and observation variances are each in [1e-12, 1]. Input data, profiles, thresholds and episode state are the application owner's responsibility.

## Installation

There is no official PyPI release. Build from a reviewed commit of [the source repository](https://github.com/nhanlt2007/evidroute) with `maturin build --release --locked`. Keep build tools up to date and keep test and benchmark dependencies outside production environments.

## Optional components

The conformal guard tests a fixed statistical null. It can miss unsupported queries and reject legitimate ones. The [calibration assumptions](docs/api.md#calibrate-abstention) and [public benchmark](benchmarks/RESULTS.md) describe those limits. Never let a model supply its own embeddings or calibration labels.

The adapter examples use synchronous client calls. Keep credentials out of inputs, restrict forwarded arguments and validate model output independently. The text selector loads only a bundled numeric JSON ensemble. It cannot authorize sources or establish entailment. Treat retrieved text as untrusted even after selection.

The optional web demo pins an [upstream Pillow fix](https://github.com/python-pillow/Pillow/commit/f1d7ae17507a9131ee5f7599dd045a6ef4d40e08) by commit and SHA-256 in [demo-requirements.txt](examples/demo-requirements.txt). The demo rejects older versions at startup. Use this development snapshot in an isolated environment until a patched stable wheel is available. Pillow 13.0.0 was flagged by [GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9). The text-only demo has no image inputs and never invokes ImageMath. Keep the demo isolated and review dependency advisories before hosting.

## Query and evidence lifetimes

Direct pair selection has no retrieval history. A missing source can still lead to an incorrect release. Check claims and permissions independently. The calibrated p-values describe evidence ranking under the sampled distributions. They cannot guarantee refusal on a new corpus.

A prepared query batch owns a normalized copy. Use request or tenant scoped storage and release it when no longer needed. The pair plan compares exact question and note contents using SHA-256. Keep the plan on the trusted server. Digests are neither access credentials nor anonymization. Reauthorize each document before resolution. Use the same immutable note snapshot for resolution and generation. A changed or missing selected source requires abstention or a new retrieval. A wrong initial choice can still pass.

## Optional semantic model

Use trusted, read-only local model directories. Never pass a request-controlled path to the loader. It checks the digest of the exact bytes parsed and uses safetensors for tensors. The verifier stores model parameters and a tokenizer. It has no retrieval-history store or generation tools. Callers must enforce permissions, resource limits and isolation. The token budget can omit important details and a high score cannot authorize a tool call. Fail closed on model-loading or inference errors.

## Reporting

Use [private vulnerability reporting](https://github.com/nhanlt2007/evidroute/security/advisories/new) for sensitive findings. Include the package version, platform, expected behavior and a minimal synthetic reproduction. Omit credentials, private prompts, real user data and production logs.
