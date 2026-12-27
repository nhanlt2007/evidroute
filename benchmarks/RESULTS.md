# EvidRoute 1.1.0 · HotpotQA · distractor validation

80 unsupported calibration cases. 120 disjoint test questions, each evaluated with and without the two labeled sources. α = 0.05.

| Policy | Abstain on unsupported | Answerable released | Citation precision | Citation recall | Context saved | P50 µs | P99 µs |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| RAG · all five | 0.00% | 120/120 | 20.00% | 100.00% | 0.00% | 4.333 | 12.75 |
| EvidRoute · geometry | 98.33% | 21/120 | 76.09% | 14.58% | 97.27% | 34.083 | 81.417 |
| BGE · top two | 0.00% | 120/120 | 44.38% | 88.75% | 62.06% | 138719.792 | 158278.292 |
| BGE + null calibration | 94.17% | 82/120 | 83.15% | 61.67% | 87.96% | 138745.375 | 158307.5 |

BGE median time / EvidRoute median time = **4070.06×**. E5 vectors are cached for all policies. BGE adds pair tokenization and cross-encoder inference on MPS. EvidRoute includes fitting the five-vector basis and applying the guard.

This is a paired evidence-selection test. Gold titles define support. Removing them creates synthetic negatives that may contain alternative evidence. Every selected title counts as a citation, including on negatives. Abstentions reduce recall. Savings count E5 passage tokens across all cases, including rejected requests. No answer generation is measured.

[Protocol](README.md#public-evaluation) · [Counts and environment](results.json)

## Two-source text selector

Separate run from [pairs.json](pairs.json). Five English title/body passages per pool. Validation includes the original and diagnostic subsets and informed the choice of α = 0.015. Independent questions come from a separate shard after threshold selection. P50 and P99 include parsing and scoring, excluding the first model load.

| Pool | Refusal | Precision | Recall | Both sources | Context saved | P50 µs | P99 µs |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| original | 98.33% | 96.12% | 92.92% | 109/120 | 84.14% | 970.167 | 1618.667 |
| validation | 98.36% | 96.72% | 91.47% | 4824/5357 | 84.95% | 972.875 | 1418.875 |
| diagnostic_400 | 97.75% | 96.01% | 90.25% | 356/400 | 85.26% | 975.958 | 1447.208 |
| independent | 98.65% | 97.51% | 94.10% | 1861/2000 | 84.00% | 954.25 | 1418.291 |
| post_freeze | 98.55% | 97.36% | 92.98% | 1839/2000 | 84.23% | 941.542 | 1451.625 |

**Partial evidence challenge.** The post-freeze questions also ran twice with just one gold source present. The selector refused 3542/4000 pools (88.55%). The table measures refusal when both gold sources are absent. Partial cases count only in this separate check.

## Batch scoring

1,024 float64 queries × 768 dimensions, 32 cached sources. Times cover a whole batch including Python conversion. Five warm-ups and 100 timed batches per implementation.

| Implementation | P50 µs | P99 µs | P50 / Rust |
| :-- | --: | --: | --: |
| numpy_loop | 6704.855 | 6938.209 | 8.14× |
| numpy_batch | 3063.917 | 3799.5 | 3.72× |
| numpy_qr | 491.291 | 535.708 | 0.60× |
| rust | 823.208 | 1043.042 | 1.00× |
