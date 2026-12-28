# EvidRoute 1.6.0 · HotpotQA · distractor validation

80 unsupported calibration cases. 120 disjoint test questions, each evaluated with and without the two labeled sources. α = 0.05.

| Policy | Abstain on unsupported | Answerable released | Citation precision | Citation recall | Context saved | P50 µs | P99 µs |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| RAG · all five | 0.00% | 120/120 | 20.00% | 100.00% | 0.00% | 4.208 | 7.708 |
| EvidRoute · geometry | 98.33% | 21/120 | 76.09% | 14.58% | 97.27% | 35.0 | 55.916 |
| BGE · top two | 0.00% | 120/120 | 44.38% | 88.75% | 62.06% | 139484.833 | 162149.374 |
| BGE + null calibration | 94.17% | 82/120 | 83.15% | 61.67% | 87.96% | 139510.333 | 162174.915 |

BGE median time / EvidRoute median time = **3985.28×**. E5 vectors are cached for all policies. BGE adds pair tokenization and cross-encoder inference on MPS. EvidRoute includes fitting the five-vector basis and applying the guard.

This is a paired evidence-selection test. Gold titles define support. Removing them creates synthetic negatives that may contain alternative evidence. Every selected title counts as a citation, including on negatives. Abstentions reduce recall. Savings count E5 passage tokens across all cases, including rejected requests. No answer generation is measured.

[Protocol](README.md#public-evaluation) · [Counts and environment](results.json)

## Two-source text selector

Separate run from [pairs.json](pairs.json). Five English title/body passages per pool. Validation includes the original and diagnostic subsets and informed the choice of α = 0.015. The independent, post_freeze and fresh groups use separate ranges of a second shard. The partial-evidence cutoff is 0.076. The 1.3 holdout uses remaining title-disjoint questions. P50 and P99 include parsing and scoring, excluding the first model load.

| Pool | Refusal | Precision | Recall | Both sources | Context saved | P50 µs | P99 µs |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| original | 100.00% | 98.65% | 91.25% | 108/120 | 84.83% | 6353.292 | 11384.75 |
| validation | 99.44% | 98.53% | 91.10% | 4837/5357 | 85.40% | 6257.334 | 10648.75 |
| diagnostic_400 | 99.00% | 98.50% | 90.38% | 360/400 | 85.82% | 6726.75 | 11645.583 |
| independent | 99.30% | 98.65% | 93.38% | 1857/2000 | 84.36% | 5946.041 | 10390.667 |
| post_freeze | 99.35% | 98.64% | 92.22% | 1832/2000 | 84.57% | 6021.708 | 10590.291 |
| fresh | 99.15% | 98.28% | 91.50% | 1815/2000 | 84.49% | 5931.0 | 10921.792 |
| holdout_13 | 99.53% | 98.98% | 91.28% | 969/1067 | 84.73% | 5742.541 | 10371.0 |

### One missing source

Each question runs twice, each time with one gold title and four distractors. Both policies receive only the question and five current notes. Neither uses a prior selection. Recall uses complete pools. Each pair of columns belongs to a single operating point.

| Pool | Partial trials | Refusal · 0.076 | Recall · 0.076 | Refusal · 0.025 | Recall · 0.025 |
| :-- | --: | --: | --: | --: | --: |
| original | 240 | 92.50% | 91.25% | 98.75% | 79.58% |
| validation | 10714 | 93.84% | 91.10% | 98.37% | 76.44% |
| diagnostic_400 | 800 | 93.88% | 90.38% | 98.38% | 80.12% |
| independent | 4000 | 93.55% | 93.38% | 98.35% | 79.85% |
| post_freeze | 4000 | 93.35% | 92.22% | 98.22% | 78.75% |
| fresh | 4000 | 93.88% | 91.50% | 98.02% | 77.35% |
| holdout_13 | 2134 | 94.05% | 91.28% | 98.31% | 78.35% |
| Pooled · last four | 14134 | 93.66% | 92.20% | 98.22% | 78.60% |

Token totals and timings exclude partial trials. The strict replay tightens only the partial cutoff and keeps the complete-pool denominator unchanged. The independent, post_freeze and fresh slices appeared in 1.2. See the [sampling protocol](README.md#two-source-text-selector).

### Optional semantic verifier

The local MiniLM adapter scores shortlisted pairs. Both operating points use the same five current notes. Score cutoffs were chosen on validation. The pooled replay excludes validation. See [counts and intervals](semantic.json) and [training details](README.md#semantic-pair-verifier).

| Slice | Setting | Cutoff | Missing one · refusal | Both present · recall | Both missing · refusal |
| :-- | :-- | --: | --: | --: | --: |
| validation | default | 0.0 | 95.22% | 90.66% | 99.61% |
| validation | strict | 2.05 | 98.32% | 79.81% | 99.93% |
| pooled | default | 0.0 | 95.19% | 92.06% | 99.67% |
| pooled | strict | 2.05 | 98.21% | 81.65% | 99.97% |

## Batch scoring

1,024 float64 queries × 768 dimensions, 32 cached sources. Times cover a whole batch including Python conversion. Five warm-ups and 100 timed batches per implementation.

| Implementation | P50 µs | P99 µs | P50 / Rust |
| :-- | --: | --: | --: |
| numpy_loop | 6776.959 | 7265.917 | 9.58× |
| numpy_batch | 2960.521 | 3635.709 | 4.19× |
| numpy_qr | 523.438 | 650.667 | 0.74× |
| rust | 707.062 | 1269.291 | 1.00× |

### Reusing a fixed query matrix

Prepare once per input, then rescore against compatible corpora. Both prepared implementations normalize in advance. Each call still computes all projections and nearest sources. No result cache.

| Phase | Rust P50 / P99 µs | NumPy QR P50 / P99 µs | NumPy / Rust P50 |
| :-- | --: | --: | --: |
| prepare | 944.104 / 1325.709 | 699.458 / 828.167 | 0.74× |
| prepared | 214.855 / 303.666 | 290.333 / 400.875 | 1.35× |

Additional prepared baselines use the same pre-normalized queries and reconstruct the projection directly.

| Prepared implementation | P50 µs | P99 µs | P50 / Rust |
| :-- | --: | --: | --: |
| numpy_loop_prepared | 5569.124 | 5906.042 | 25.92× |
| numpy_batch_prepared | 2033.25 | 2480.583 | 9.46× |
| numpy_prepared | 290.333 | 400.875 | 1.35× |
| rust_prepared | 214.855 | 303.666 | 1.00× |

### Prepared matrix output

1,024 normalized queries × 768 dimensions. Float64 in and out. The Rust timer includes converting the read-only result to a NumPy view. Both NumPy baselines return the same three columns. Each run checks absolute error ≤ 1e-10. Source fitting, query normalization and text selection are excluded.

| Sources | Rust P50 / P99 µs | Direct NumPy P50 / P99 µs | NumPy QR P50 / P99 µs | Direct / Rust | QR / Rust |
| :-- | --: | --: | --: | --: | --: |
| 5 | 60.771 / 139.791 | 2000.417 / 2295.333 | 485.479 / 677.917 | 32.92× | 7.99× |
| 32 | 194.021 / 263.5 | 2070.417 / 2415.875 | 255.312 / 320.541 | 10.67× | 1.32× |

### Prepared sparse queries

1,024 queries with 16 nonzero coordinates each. Each implementation reuses normalized queries and a fitted space. Warm timings exclude construction of feature tables and sparse indices. Both NumPy paths reuse QR. The sparse reference gathers only active features. Timings are P50 in µs per batch.

| Sources × dimensions | Rust | Dense QR | Sparse QR | vs dense QR | vs sparse QR |
|---|---:|---:|---:|---:|---:|
| 5 × 768 | 41.416 | 457.021 | 195.438 | 11.03× | 4.72× |
| 32 × 768 | 57.729 | 239.417 | 438.583 | 4.15× | 7.60× |
| 5 × 8192 | 46.792 | 1248.146 | 196.959 | 26.67× | 4.21× |
| 32 × 8192 | 63.895 | 2181.667 | 480.812 | 34.14× | 7.53× |
