# EvidRoute 1.0.0 · HotpotQA · distractor validation

80 unsupported calibration cases. 120 disjoint test questions, each evaluated with and without the two labeled sources. α = 0.05.

| Policy | Abstain on unsupported | Answerable released | Citation precision | Citation recall | Context saved | P50 µs | P99 µs |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| RAG · all five | 0.00% | 120/120 | 20.00% | 100.00% | 0.00% | 2.958 | 11.0 |
| EvidRoute | 98.33% | 21/120 | 76.09% | 14.58% | 97.27% | 34.083 | 48.333 |
| BGE · top two | 0.00% | 120/120 | 44.38% | 88.75% | 62.06% | 142078.042 | 167616.292 |
| BGE + null calibration | 94.17% | 82/120 | 83.15% | 61.67% | 87.96% | 142103.125 | 167641.167 |

BGE median time / EvidRoute median time = **4168.59×**. E5 vectors are cached for all policies. BGE adds pair tokenization and cross-encoder inference on MPS. EvidRoute includes fitting the five-vector basis and applying the guard.

This is a paired evidence-selection test. Gold titles define support. Removing them creates synthetic negatives that may contain alternative evidence. Every selected title counts as a citation, including on negatives. Abstentions reduce recall. Savings count E5 passage tokens across all cases, including rejected requests. No answer generation is measured.

[Protocol](README.md#public-evaluation) · [Counts and environment](results.json)

## Batch scoring

1,024 float64 queries × 768 dimensions, 32 cached sources. Times cover a whole batch including Python conversion. Five warm-ups and 100 timed batches per implementation.

| Implementation | P50 µs | P99 µs | P50 / Rust |
| :-- | --: | --: | --: |
| numpy_loop | 6828.666 | 7682.583 | 4.54× |
| numpy_batch | 3187.604 | 3880.625 | 2.12× |
| rust | 1504.251 | 1996.25 | 1.00× |
