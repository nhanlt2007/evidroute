# Changelog

## 1.7.0

- Train the optional English pair verifier on matched complete and incomplete evidence with both missing-source directions. Increase its input budget from 160 to 256 tokens. Update the adapter and recheck thresholds on your own data.
- Reduce temporary storage for dense evidence pools and bypass parallel dispatch on single tiles. Keep the same float64 outputs.
- Measure synchronous text latency separately from dense matrix scoring. Publish six dense batch sizes and regression tests for scratch-buffer boundaries.

## 1.6.0

- Add the opt-in local `SemanticSelector` and a trained rank-12 adapter. The existing tree selector remains dependency-free. The new policy returns a margin and original note indices.
- Evaluate both policies on the same complete, partially supported and unsupported pools. Publish separate operating points and threshold bounds.
- Reuse SIMD broadcasts across eight documents on eligible sparse rows. Hoist bounds checks in the dense batch loop.
- Check model bytes before parsing. Exercise input permutations, segment control IDs and missing-source cases on the loaded model.

## 1.5.0

- Expand the two-source training set to 46,302 questions. Preserve calibration and evaluation pools. Change the default partial cutoff from 0.072 to 0.076. Recheck selection rates before upgrading.
- Skip zero coordinates in eligible prepared query matrices. Build the feature-major document cache lazily and preserve the stable residual fallback.
- Compare warmed sparse scoring against both dense and sparse-aware NumPy QR. Document partial-source refusals together with complete-pool recall.

## 1.4.0

- Compare sentence-level evidence and alternative titles in the two-source selector. Retrain the numeric model and change the default partial cutoff from 0.08 to 0.072. Existing applications should recheck release rates.
- Score five-source pools with a four-query SIMD tile and expose `Evidence.score_matrix` for read-only packed results. Keep the tuple API unchanged.
- Measure prepared matrix performance against direct NumPy projection and optimized NumPy QR on five and 32 sources.

## 1.3.0

- Retrain direct two-source selection with pair comparisons against the other three notes. Change the default partial cutoff from 0.085 to 0.08. Selections and p-values may change.
- Measure strict and default cutoffs independently, with no prior source plan. Add a title-disjoint evaluation slice.
- Use four-query by four-source SIMD tiles, reuse per-worker scratch space and validate actual buffer dimensions before copying.

## 1.2.0

- Train on partial evidence and add a second calibration gate to `select_pair`. Decisions can change for existing callers.
- Add `pin_pair` to check the survival of both selected sources across retrieval stages. Report direct and pinned refusal independently.
- Process four queries against two sources per SIMD tile. Add `prepare_queries` for repeated scoring across corpora.

## 1.1.0

- Add the opt-in `select_pair` English two-hop selector, its numeric model, training recipe and separate held-out evaluation.
- Reuse a QR transform on well-conditioned spans and score four rows per SIMD tile. Add the same shortcut to the NumPy comparison.
- Pin the optional Gradio demo to a patched Pillow source archive and reject older builds.

## 1.0.0

- Add an opt-in Rust split conformal guard, an energy floor, explicit NoEvidence decisions and ordered SIMD/Rayon batch scoring. Existing single-vector calls still return alignment scores without gating.
- Publish a [paired HotpotQA study](benchmarks/RESULTS.md) and separate deterministic offline evaluation. The conservative guard trades recall for rejection of missing evidence.
- Add optional sync adapters for OpenAI Responses, LangChain and LlamaIndex, plus CLI and Gradio demos.
- Add a compact Vietnamese note selector and Qwen citation prompt. The 24-case development challenge produced eight correct abstentions and two false refusals.
- Retain the 0.3 cutoff and index binding. Refit calibration after changing encoder, corpus or retrieval policy.

## 0.3.0

### Migration from 0.2

- `Evidence` now uses `rtol=1e-6` by default. Nearly duplicate rows can produce a lower effective rank and a higher residual. Refit cached bases and recalibrate thresholds. Explicit `rtol=1e-10` restores the previous cutoff, with greater sensitivity to roundoff.
- Call `rank` and `extract` on the same `PassageIndex` instance. A ranking from a different index now raises `ValueError` even if its shape matches. Build a new index when the corpus or source order changes.

### Implementation

- Rebuild retained directions with QR after singular value selection. Normalize extreme magnitudes with a scaled fallback and use independent SIMD accumulators for long vectors.
- Pass compatible float32 and float64 buffers as checked snapshots to the Rust core. Python lists still work without NumPy.
- Resolve zero-based citation IDs with `resolve_citations`. Empty, duplicate or invalid selections return `None`.
- Add [paired quote checks, cached scoring comparisons and a separate source-selection study](benchmarks/README.md). Exercise numerical regressions and boundary inputs on Linux, macOS and Windows in CI.

## 0.2.0

Introduced hybrid passage ranking, sentence excerpts and a [Vietnamese retrieval audit](benchmarks/README.md#hybrid-excerpt-audit).
