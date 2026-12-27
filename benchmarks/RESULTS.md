# EvidRoute 1.2.0 · HotpotQA · distractor validation

80 unsupported calibration cases. 120 disjoint test questions, each evaluated with and without the two labeled sources. α = 0.05.

| Policy | Abstain on unsupported | Answerable released | Citation precision | Citation recall | Context saved | P50 µs | P99 µs |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| RAG · all five | 0.00% | 120/120 | 20.00% | 100.00% | 0.00% | 4.292 | 12.25 |
| EvidRoute · geometry | 98.33% | 21/120 | 76.09% | 14.58% | 97.27% | 34.25 | 55.042 |
| BGE · top two | 0.00% | 120/120 | 44.38% | 88.75% | 62.06% | 158391.417 | 267647.708 |
| BGE + null calibration | 94.17% | 82/120 | 83.15% | 61.67% | 87.96% | 158417.125 | 267673.5 |

BGE median time / EvidRoute median time = **4624.57×**. E5 vectors are cached for all policies. BGE adds pair tokenization and cross-encoder inference on MPS. EvidRoute includes fitting the five-vector basis and applying the guard.

This is a paired evidence-selection test. Gold titles define support. Removing them creates synthetic negatives that may contain alternative evidence. Every selected title counts as a citation, including on negatives. Abstentions reduce recall. Savings count E5 passage tokens across all cases, including rejected requests. No answer generation is measured.

[Protocol](README.md#public-evaluation) · [Counts and environment](results.json)

## Two-source text selector

Separate run from [pairs.json](pairs.json). Five English title/body passages per pool. Validation includes the original and diagnostic subsets and informed the choice of α = 0.015. The independent, post_freeze and fresh groups use separate ranges of a second shard. The partial-evidence cutoff is 0.085. P50 and P99 include parsing and scoring, excluding the first model load.

| Pool | Refusal | Precision | Recall | Both sources | Context saved | P50 µs | P99 µs |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| original | 99.17% | 97.37% | 92.50% | 109/120 | 84.38% | 1921.917 | 3334.291 |
| validation | 98.94% | 97.57% | 90.69% | 4797/5357 | 85.27% | 1942.375 | 2993.083 |
| diagnostic_400 | 98.75% | 97.01% | 89.25% | 352/400 | 85.68% | 1967.25 | 3201.084 |
| independent | 98.80% | 97.71% | 92.72% | 1838/2000 | 84.28% | 1977.292 | 3331.209 |
| post_freeze | 99.15% | 98.24% | 92.05% | 1825/2000 | 84.55% | 1975.625 | 3283.083 |
| fresh | 99.05% | 97.86% | 91.25% | 1804/2000 | 84.43% | 2017.042 | 3495.375 |

### One missing source

Each question runs twice, retaining one labeled title and four distractors. Direct selection sees just that pool. Pinned selection first sees a full retrieval with both titles, chooses a pair without labels and checks whether its exact content survives. It cannot protect against an initially incorrect pair. Recall uses complete pools for both policies.

| Pool | Partial trials | Direct refusal | Pinned refusal | Recall |
| :-- | --: | --: | --: | --: |
| original | 240 | 92.08% | 98.33% | 92.50% |
| validation | 10714 | 91.64% | 98.81% | 90.69% |
| diagnostic_400 | 800 | 91.50% | 98.50% | 89.25% |
| independent | 4000 | 91.60% | 99.02% | 92.72% |
| post_freeze | 4000 | 91.15% | 99.20% | 92.05% |
| fresh | 4000 | 91.52% | 98.95% | 91.25% |

The 1.1 post_freeze slice had 3,542 direct refusals in 4,000 trials (88.55%). The fresh slice reserves the next 2,000 questions for 1.2. Token totals and timings above exclude partial trials and the optional pinning step.

## Batch scoring

1,024 float64 queries × 768 dimensions, 32 cached sources. Times cover a whole batch including Python conversion. Five warm-ups and 100 timed batches per implementation.

| Implementation | P50 µs | P99 µs | P50 / Rust |
| :-- | --: | --: | --: |
| numpy_loop | 6859.188 | 7148.542 | 9.38× |
| numpy_batch | 3931.813 | 4517.333 | 5.38× |
| numpy_qr | 512.646 | 623.583 | 0.70× |
| rust | 731.0 | 900.167 | 1.00× |

### Reusing a fixed query matrix

Prepare once per input, then rescore against compatible corpora. Both prepared implementations normalize in advance. Each call still computes all projections and nearest sources. No result cache.

| Phase | Rust P50 / P99 µs | NumPy QR P50 / P99 µs | NumPy / Rust P50 |
| :-- | --: | --: | --: |
| prepare | 943.438 / 1135.0 | 712.354 / 817.666 | 0.76× |
| prepared | 270.479 / 787.083 | 297.938 / 367.666 | 1.10× |
