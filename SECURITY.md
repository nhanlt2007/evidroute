# Security and operational limits

EvidRoute runs in the caller's process. The runtime has no network client, credential handling, telemetry or model downloads. The optional benchmark preparation uses local model files. Installing build tools and downloading benchmark assets are separate steps.

- Authenticate and authorize access to sources before retrieval. Restrict quotes to the selected, authorized set. Preserve source IDs for display. Treat returned text as untrusted data and escape it for your UI.
- Require a separate policy for tool access and human approval for sensitive actions. Embedding similarity cannot detect all false claims, prompt injection, stale content or missing evidence. A quote check establishes text equality only.
- Use a single owner per guard. Only dispatch after `continue`. Reserve an upper bound on actual cost and enforce provider limits independently. An in-memory guard does not persist across restarts or coordinate processes. Missing or inaccurate telemetry can undermine its decisions.
- Reject oversized payloads before decoding, limit concurrency and set timeouts in the host. PyO3 converts Python objects before Rust validation. Native extensions run in process. Use the documented Python API and plain data, never untrusted Python objects.
- Treat invalid inputs and infeasible plans as blocked actions. Avoid fallbacks that silently increase the budget or bypass a failed check.

| Operation | Limit |
| --- | --- |
| Evidence | 1–128 finite nonzero vectors, dimensions 1–8192 |
| Context selection | 1–4096 positive token counts and finite scores per query |
| Quotes | 4096 source units, 128 claims, 16,384 characters per checked unit |
| Guard | 256 UTF-8 bytes per key, 2–10 repetitions, up to 80 stored keys |
| Routing | 1–4096 pairs, 8 million DP cells after cost scaling |

Use nonnegative integer costs in one unit. Costs and budgets fit in unsigned 64-bit integers. Guard budgets and step caps must be positive. Guard process and observation variances are each in [1e-12, 1]. Input data, profiles, thresholds and episode state are the application owner's responsibility.

## Reporting

Use [private vulnerability reporting](https://github.com/nhanlt2007/evidroute/security/advisories/new) for sensitive findings. Include the package version, platform, expected behavior and a minimal synthetic reproduction. Omit credentials, private prompts, real user data and production logs.
