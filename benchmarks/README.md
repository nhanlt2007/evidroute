# Reproducing the measurements

## Vietnamese passage retrieval

[Aggregate results](replay.json) · [Embedding preparation](embed.py) · [Scoring script](replay.py)

We use the Vietnamese portion of [XQuAD](https://github.com/google-deepmind/xquad) by Artetxe, Ruder and Yogatama and [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base). No passages, model weights or embeddings are shipped. Consult the upstream terms before downloading.

1. Verify the pinned dataset SHA-256. For each of 240 distinct passages, choose the question whose ID has the smallest SHA-256 digest. This samples one question per passage, not the full XQuAD benchmark.
2. Keep all passages in the same search index. Reserve zero-based article indices congruent to 2 modulo 3 for testing, yielding 16 test articles and 32 calibration articles. No question from a test article determines a cutoff.
3. Encode with E5 query and passage prefixes, truncating at 256 tokens. Mean-pool with the attention mask, normalize and rank by dot product. Count the full unprefixed text of each selected passage with the E5 tokenizer without special tokens. Other tokenizers will give different numbers.
4. Fit a score gap on the 158 calibration queries that retrieve the annotation in the top five. Two misses are unreachable. The smallest gap preserving these hits was about 0.0307502. Compare the top five, this gap and zero gap on test questions. The token cap is deliberately nonbinding. Zero gap retains all tied leaders.
5. Count an annotated hit if the original passage survives. This is a retrieval proxy. Other passages may answer the same question. The sample is small and repeated questions within articles are correlated. The study does not establish a universal savings rate.

### A harder control

For each query build two five-passage sets. The positive set contains the labeled passage plus the four closest other passages. The negative set contains only the five closest other passages. Fit each score threshold to maximize balanced accuracy on calibration pairs, breaking ties in favor of the higher threshold.

| Score | Accept with label | Reject without label | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Maximum cosine | 56/80 | 67/80 | 76.88% |
| 1 − projection residual | 44/80 | 68/80 | 70.00% |
| Arithmetic mean of both | 57/80 | 63/80 | 75.00% |

The cosine baseline wins on this split. The inputs are query embeddings, not generated claims. The label indicates presence of one annotated passage. It cannot certify the truth or falsity of a response.

### Commands

Run from the repository root after installing EvidRoute. These optional dependencies are for the study only. Use CPython 3.12, sufficient disk for E5, and a fresh environment. Embeddings may vary slightly across hardware and library builds.

```sh
python -m pip install numpy==2.5.5 torch==2.16.0 transformers==5.27.1 tokenizers==0.23.3
mkdir -p .cache
curl -fL https://raw.githubusercontent.com/google-deepmind/xquad/7d30520c717524000f0d9d2f9c10a069acd9d285/xquad.vi.json -o .cache/xquad.vi.json
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    "intfloat/multilingual-e5-base",
    revision="d128750597153bb5987e10b1c3493a34e5a4502a",
    allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                    "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model"],
)
PY
HF_HUB_OFFLINE=1 python benchmarks/embed.py .cache/xquad.vi.json .cache/vi.npz
python benchmarks/replay.py .cache/vi.npz
```

To refresh the graphic, save the replay output to `benchmarks/replay.json` and run `python benchmarks/figure.py`.

## Timing

Run `python benchmarks/latency.py` on a release build. The script uses a fixed seed, 50 warm-ups per operation, a monotonic nanosecond timer and nearest-rank p95. [Recorded samples and summaries](latency.json) list the repetition count, median and p95 in microseconds. The timed region excludes Python startup, downloads, embedding generation, tokenization and LLM inference. The 64-request routing case has a shared budget of 192 units. A different distribution of costs changes the dynamic programming workload.

## Hybrid excerpt audit

[Raw counts](audit.json) · [Audit script](audit.py) · [Public API](../python/evidroute/passages.py)

Rebuild features with the current embedding script. In the same environment, run the following commands.

```sh
python benchmarks/audit.py .cache/xquad.vi.json .cache/vi.npz
python benchmarks/figure.py
```

The original 80 test queries became a **development set** after errors were inspected. The remaining 294 questions on these same 16 articles were scored after choosing the policy. They share passages and are not independent evidence of performance in other domains. The index has 240 paragraphs and 1,160 sentence units. The new approach spends more preprocessing time, memory and similarity computations than paragraph retrieval alone. No answer text, source labels or annotated positions enter the ranking or selection code.

- Score each sentence with 0.75 times paragraph cosine, 0.25 times sentence cosine and 0.10 times query term coverage weighted by log((1 + sentence count)/(1 + sentence frequency)). Rank each paragraph by its best sentence. Additional embeddings are prepared with the same encoder and prefixes.
- Retain up to five paragraphs within 0.02 of the maximum. Keep a single unambiguous passage intact if at most 256 tokens. Otherwise retain the two strongest sentences and each immediate predecessor, deduplicated in original order. Return full text if every sentence survived. The 256 threshold is a selection rule and does not cap total tokens.
- Count the selected original units with the same tokenizer as the top-five baseline. Context delimiters, metadata, instructions and output are excluded. Count a span hit only when one returned span in the correct passage contains an entire validated reference answer at its original offsets. The metric cannot establish sufficient context, entailment or generated answer correctness.

| Set | Annotated source | Full answer span | Text tokens | Top-five tokens | Saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibration | 157/160 | 156/160 | 30,374 | 172,959 | 82.44% |
| Original development set | 80/80 | 80/80 | 14,397 | 92,035 | 84.36% |
| Additional questions | 292/294 | 284/294 | 55,312 | 341,365 | 83.80% |

For the separate missing-source test, use the original paired five-source sets above. Score each set by its best hybrid score plus half the lead over second place. Fit the cutoff using only the 160 calibration pairs. On the original 80 pairs the gate accepted 71 positives and incorrectly accepted six negatives (90.63% balanced accuracy). On the 294 additional pairs it accepted 251 positives and incorrectly accepted 27 negatives. These are retrieval checks. No LLM generated or graded an answer. A strict quote check remains available for verbatim output.
