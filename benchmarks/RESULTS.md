# EvidRoute 1.4.0 · HotpotQA · distractor validation

80 unsupported calibration cases. 120 disjoint test questions, each evaluated with and without the two labeled sources. α = 0.05.

| Policy | Abstain on unsupported | Answerable released | Citation precision | Citation recall | Context saved | P50 µs | P99 µs |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| RAG · all five | 0.00% | 120/120 | 20.00% | 100.00% | 0.00% | 3.291 | 7.375 |
| EvidRoute · geometry | 98.33% | 21/120 | 76.09% | 14.58% | 97.27% | 37.166 | 57.417 |
| BGE · top two | 0.00% | 120/120 | 44.38% | 88.75% | 62.06% | 138372.917 | 161525.084 |
| BGE + null calibration | 94.17% | 82/120 | 83.15% | 61.67% | 87.96% | 138398.708 | 161550.543 |

BGE median time / EvidRoute median time = **3723.10×**. E5 vectors are cached for all policies. BGE adds pair tokenization and cross-encoder inference on MPS. EvidRoute includes fitting the five-vector basis and applying the guard.

This is a paired evidence-selection test. Gold titles define support. Removing them creates synthetic negatives that may contain alternative evidence. Every selected title counts as a citation, including on negatives. Abstentions reduce recall. Savings count E5 passage tokens across all cases, including rejected requests. No answer generation is measured.

[Protocol](README.md#public-evaluation) · [Counts and environment](results.json)

## Two-source text selector

Separate run from [pairs.json](pairs.json). Five English title/body passages per pool. Validation includes the original and diagnostic subsets and informed the choice of α = 0.015. The independent, post_freeze and fresh groups use separate ranges of a second shard. The partial-evidence cutoff is 0.072. The 1.3 holdout uses remaining title-disjoint questions. P50 and P99 include parsing and scoring, excluding the first model load.

| Pool | Refusal | Precision | Recall | Both sources | Context saved | P50 µs | P99 µs |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| original | 99.17% | 97.32% | 90.83% | 107/120 | 84.58% | 5185.709 | 9078.125 |
| validation | 99.25% | 98.16% | 90.92% | 4820/5357 | 85.37% | 5123.542 | 8329.208 |
| diagnostic_400 | 98.50% | 97.57% | 90.50% | 360/400 | 85.58% | 5324.125 | 8731.583 |
| independent | 99.35% | 98.73% | 92.95% | 1849/2000 | 84.43% | 5166.166 | 8342.875 |
| post_freeze | 99.50% | 98.77% | 92.20% | 1831/2000 | 84.61% | 5189.875 | 8368.208 |
| fresh | 98.95% | 97.76% | 91.55% | 1810/2000 | 84.43% | 5156.583 | 8334.416 |
| holdout_13 | 99.53% | 98.89% | 91.85% | 974/1067 | 84.66% | 5211.333 | 8088.292 |

### One missing source

Each question runs twice, each time with one gold title and four distractors. Both policies receive only the question and five current notes. Neither uses a prior selection. Recall uses complete pools. Each pair of columns belongs to a single operating point.

| Pool | Partial trials | Refusal · 0.072 | Recall · 0.072 | Refusal · 0.025 | Recall · 0.025 |
| :-- | --: | --: | --: | --: | --: |
| original | 240 | 94.17% | 90.83% | 99.17% | 70.83% |
| validation | 10714 | 93.21% | 90.92% | 98.32% | 73.67% |
| diagnostic_400 | 800 | 92.88% | 90.50% | 98.12% | 76.38% |
| independent | 4000 | 93.25% | 92.95% | 98.45% | 77.68% |
| post_freeze | 4000 | 92.78% | 92.20% | 98.12% | 76.12% |
| fresh | 4000 | 93.32% | 91.55% | 98.00% | 75.70% |
| holdout_13 | 2134 | 93.77% | 91.85% | 98.13% | 75.82% |

Token totals and timings exclude partial trials. The strict replay tightens only the partial cutoff and keeps the complete-pool denominator unchanged. The independent, post_freeze and fresh slices appeared in 1.2. See the [sampling protocol](README.md#two-source-text-selector).

## Batch scoring

1,024 float64 queries × 768 dimensions, 32 cached sources. Times cover a whole batch including Python conversion. Five warm-ups and 100 timed batches per implementation.

| Implementation | P50 µs | P99 µs | P50 / Rust |
| :-- | --: | --: | --: |
| numpy_loop | 6772.208 | 7517.375 | 10.16× |
| numpy_batch | 2780.626 | 2871.834 | 4.17× |
| numpy_qr | 482.688 | 520.666 | 0.72× |
| rust | 666.354 | 1181.708 | 1.00× |

### Reusing a fixed query matrix

Prepare once per input, then rescore against compatible corpora. Both prepared implementations normalize in advance. Each call still computes all projections and nearest sources. No result cache.

| Phase | Rust P50 / P99 µs | NumPy QR P50 / P99 µs | NumPy / Rust P50 |
| :-- | --: | --: | --: |
| prepare | 843.959 / 1361.917 | 683.271 / 752.125 | 0.81× |
| prepared | 229.583 / 350.584 | 273.792 / 382.292 | 1.19× |

Additional prepared baselines use the same pre-normalized queries and reconstruct the projection directly.

| Prepared implementation | P50 µs | P99 µs | P50 / Rust |
| :-- | --: | --: | --: |
| numpy_loop_prepared | 5481.979 | 5829.417 | 23.88× |
| numpy_batch_prepared | 1824.146 | 2003.208 | 7.95× |
| numpy_prepared | 273.792 | 382.292 | 1.19× |
| rust_prepared | 229.583 | 350.584 | 1.00× |

### Prepared matrix output

1,024 normalized queries × 768 dimensions. Float64 in and out. The Rust timer includes converting the read-only result to a NumPy view. Both NumPy baselines return the same three columns. Each run checks absolute error ≤ 1e-10. Source fitting, query normalization and text selection are excluded.

| Sources | Rust P50 / P99 µs | Direct NumPy P50 / P99 µs | NumPy QR P50 / P99 µs | Direct / Rust | QR / Rust |
| :-- | --: | --: | --: | --: | --: |
| 5 | 56.167 / 91.417 | 1911.125 / 2254.583 | 432.667 / 574.333 | 34.03× | 7.70× |
| 32 | 220.188 / 327.458 | 1848.312 / 2072.625 | 247.729 / 309.75 | 8.39× | 1.13× |
