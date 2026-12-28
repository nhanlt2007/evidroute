# EvidRoute 1.3.0 · HotpotQA · distractor validation

80 unsupported calibration cases. 120 disjoint test questions, each evaluated with and without the two labeled sources. α = 0.05.

| Policy | Abstain on unsupported | Answerable released | Citation precision | Citation recall | Context saved | P50 µs | P99 µs |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| RAG · all five | 0.00% | 120/120 | 20.00% | 100.00% | 0.00% | 5.083 | 27.708 |
| EvidRoute · geometry | 98.33% | 21/120 | 76.09% | 14.58% | 97.27% | 46.917 | 75.5 |
| BGE · top two | 0.00% | 120/120 | 44.38% | 88.75% | 62.06% | 143498.666 | 168349.875 |
| BGE + null calibration | 94.17% | 82/120 | 83.15% | 61.67% | 87.96% | 143531.0 | 168384.458 |

BGE median time / EvidRoute median time = **3058.56×**. E5 vectors are cached for all policies. BGE adds pair tokenization and cross-encoder inference on MPS. EvidRoute includes fitting the five-vector basis and applying the guard.

This is a paired evidence-selection test. Gold titles define support. Removing them creates synthetic negatives that may contain alternative evidence. Every selected title counts as a citation, including on negatives. Abstentions reduce recall. Savings count E5 passage tokens across all cases, including rejected requests. No answer generation is measured.

[Protocol](README.md#public-evaluation) · [Counts and environment](results.json)

## Two-source text selector

Separate run from [pairs.json](pairs.json). Five English title/body passages per pool. Validation includes the original and diagnostic subsets and informed the choice of α = 0.015. The independent, post_freeze and fresh groups use separate ranges of a second shard. The partial-evidence cutoff is 0.08. The 1.3 holdout uses remaining title-disjoint questions. P50 and P99 include parsing and scoring, excluding the first model load.

| Pool | Refusal | Precision | Recall | Both sources | Context saved | P50 µs | P99 µs |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| original | 99.17% | 97.32% | 90.83% | 107/120 | 84.72% | 2807.959 | 4541.083 |
| validation | 99.27% | 98.14% | 90.69% | 4806/5357 | 85.42% | 2921.042 | 4450.167 |
| diagnostic_400 | 98.50% | 97.55% | 89.75% | 357/400 | 85.73% | 2978.25 | 4548.333 |
| independent | 99.10% | 98.34% | 93.02% | 1848/2000 | 84.38% | 2892.959 | 4352.875 |
| post_freeze | 99.40% | 98.44% | 91.65% | 1816/2000 | 84.68% | 2842.292 | 4317.5 |
| fresh | 99.20% | 98.09% | 90.92% | 1799/2000 | 84.62% | 2799.709 | 4306.5 |
| holdout_13 | 99.34% | 98.59% | 91.75% | 972/1067 | 84.64% | 2799.458 | 4200.208 |

### One missing source

Each question runs twice, each time with one gold title and four distractors. Both policies receive only the question and five current notes. Neither uses a prior selection. Recall uses complete pools. Each pair of columns belongs to a single operating point.

| Pool | Partial trials | Refusal · 0.08 | Recall · 0.08 | Refusal · 0.02 | Recall · 0.02 |
| :-- | --: | --: | --: | --: | --: |
| original | 240 | 93.75% | 90.83% | 98.75% | 67.50% |
| validation | 10714 | 92.76% | 90.69% | 98.82% | 64.56% |
| diagnostic_400 | 800 | 92.50% | 89.75% | 99.00% | 68.12% |
| independent | 4000 | 92.80% | 93.02% | 98.58% | 70.12% |
| post_freeze | 4000 | 92.40% | 91.65% | 98.75% | 69.12% |
| fresh | 4000 | 92.88% | 90.92% | 98.62% | 68.60% |
| holdout_13 | 2134 | 93.35% | 91.75% | 98.78% | 70.34% |

Token totals and timings exclude partial trials. The strict replay tightens only the partial cutoff and keeps the complete-pool denominator unchanged. The independent, post_freeze and fresh slices appeared in 1.2. See the [sampling protocol](README.md#two-source-text-selector).

## Batch scoring

1,024 float64 queries × 768 dimensions, 32 cached sources. Times cover a whole batch including Python conversion. Five warm-ups and 100 timed batches per implementation.

| Implementation | P50 µs | P99 µs | P50 / Rust |
| :-- | --: | --: | --: |
| numpy_loop | 6967.437 | 7275.75 | 10.29× |
| numpy_batch | 2965.562 | 6115.875 | 4.38× |
| numpy_qr | 487.187 | 554.833 | 0.72× |
| rust | 677.313 | 1188.5 | 1.00× |

### Reusing a fixed query matrix

Prepare once per input, then rescore against compatible corpora. Both prepared implementations normalize in advance. Each call still computes all projections and nearest sources. No result cache.

| Phase | Rust P50 / P99 µs | NumPy QR P50 / P99 µs | NumPy / Rust P50 |
| :-- | --: | --: | --: |
| prepare | 830.354 / 1367.333 | 676.895 / 782.75 | 0.82× |
| prepared | 236.48 / 304.666 | 278.542 / 341.666 | 1.18× |

Additional prepared baselines use the same pre-normalized queries and reconstruct the projection directly.

| Prepared implementation | P50 µs | P99 µs | P50 / Rust |
| :-- | --: | --: | --: |
| numpy_loop_prepared | 5634.666 | 5918.334 | 23.83× |
| numpy_batch_prepared | 1893.188 | 2131.333 | 8.01× |
| numpy_prepared | 278.542 | 341.666 | 1.18× |
| rust_prepared | 236.48 | 304.666 | 1.00× |
