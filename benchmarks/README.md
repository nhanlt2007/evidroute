# Reproducing the measurements

## Public evaluation

[Report](RESULTS.md) · [Machine-readable totals](results.json) · [Dataset preparation](eval_public.py) · [Metrics](run_benchmarks.py)

Run `python benchmarks/run_benchmarks.py` for a deterministic synthetic sanity check with NumPy. It does not access the network or overwrite the public report. For the full run use CPython 3.12 with the release wheel, the pinned model packages from the Vietnamese study below and `pyarrow==27.0.0`. Download the [HotpotQA distractor validation split](https://huggingface.co/datasets/hotpotqa/hotpot_qa) and both models separately. Respect the original dataset and model licenses.

```sh
mkdir -p .cache
curl -fL https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet -o .cache/hotpot.parquet
python - <<'PY'
from huggingface_hub import snapshot_download
for name,rev in [
    ("intfloat/multilingual-e5-base","d128750597153bb5987e10b1c3493a34e5a4502a"),
    ("BAAI/bge-reranker-v2-m3","953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
]:
    snapshot_download(name,revision=rev,allow_patterns=["config.json","model.safetensors","tokenizer*.json","special_tokens_map.json","sentencepiece.bpe.model"])
PY
export RAYON_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
HF_HUB_OFFLINE=1 python benchmarks/run_benchmarks.py --hotpot .cache/hotpot.parquet --device mps --write
```

Use `--device cpu` or `--device cuda` on other hosts. Check the reported environment before comparing latency. A missing, modified or incomplete dataset fails the public run. Only aggregates belong in Git.

**Design.** Sort validation questions by SHA-256 of the question ID. Require exactly two gold titles and at least five distractors. Order titles by the digest of the question ID concatenated with title. Skip examples reusing a selected title. Use 80 unsupported calibration examples and the next 120 questions for evaluation. A positive pool has both annotated articles and three distractors. Its paired negative contains five distractors. Shuffle each pool deterministically. This measures selection conditional on the pool. It does not evaluate end-to-end retrieval, generated answers or open-world knowledge. The absence of a labeled title is a proxy for missing support.

**Policies.** Encode the question and title plus passage once with multilingual E5, prefixing query and passage, truncating at 256 tokens, masked mean pooling and L2 normalization. The unfiltered baseline returns all five in cosine order. EvidRoute fits a basis on each pool and returns two cosine leaders only after passing the query-level guard. The decision covers the pool and cannot certify each citation. BGE-reranker-v2-m3 scores five pairs at once, truncated to 256 tokens. Report its two highest logits both unconditionally and with an upper-tail conformal gate on the largest logit using the same negatives. Ties favor abstention.

**Metrics.** Abstention is the fraction of negative pools returning nothing. Micro precision divides selected gold titles by all titles sent, including false citations on negatives. Recall divides selected gold titles by 240 required titles. Context savings compare all forwarded tokens to all five documents across all 240 pools, counting refusals as zero. Count full unprefixed text with E5 and no special tokens. A high rejection rate can inflate savings. Check supported coverage alongside these metrics. No provider billing is inferred.

**Timing.** Use a monotonic nanosecond clock and nearest-rank p50/p99 for 240 measured decisions. Exclude model loading, embedding, calibration, token counting and generation. BGE includes pair tokenization, forward pass, host synchronization and ranking after warm-up. Rust includes the Python boundary, fitting, guard and conditional ranking. The batch test is separate. Both the vectorized and per-row NumPy implementations use cached orthogonal bases and check agreement with Rust at absolute tolerance 1e-10. Execution times depend on machine load and hardware.


## Two-source text selector

[Training](train_pairs.py) · [Evaluation](eval_pairs.py) · [Aggregate counts](pairs.json) · [Model](../python/evidroute/pair_model.json)

The selector processes **full English titles and passages**. It scores all ten unordered pairs with a 325-tree histogram gradient boosting model. Symmetric features capture term coverage, bigrams, capitalized names, local term rarity and links between titles and passages. No IDs, corpus positions or gold labels enter inference. A tied best score or no content-word overlap with the question blocks release. It uses a different input and supervision budget from the E5 and BGE baselines.

1. Apply the digest order and within-split title exclusions above. Reserve all 5,357 validation questions. Exclude their selected titles from shard 0 of the training split.
2. Set aside the first 1,000 eligible questions from training shard 0 for calibration and the next 11,000 for fitting. Reserve the four evaluation slices in step 4 **before** adding training examples. Revisit both training shards in order. Exclude previously selected questions and every selected title from validation, calibration and evaluation, including distractors. Within the training set, titles may repeat. This adds 35,302 questions. Each of the 46,302 fitting questions contributes one positive pair, two single-gold pairs and a distractor pair from the complete pool, plus all four pairs containing the surviving gold title from one partial pool. Alternate the survivor by index. Compute features within each pool before selecting these 370,416 training rows. Use float32 for fitting and full precision at inference.
3. Collect two distributions of 1,000 maximum scores, one from five distractors and one from a gold source plus four distractors. Alternate the retained gold by calibration index. Keep the no-source cutoff of 0.015. For the partial cutoff, screen validation scores from 0.012 through 0.085 in steps of 0.001. Select 0.076 for recall above 90% on validation and both development slices, then replay the deployed selector. Report the previous strict setting of 0.025 separately. Validation includes the original 120 and diagnostic 400 slices [80, 200) and [2580, 2980). These data have been evaluated in earlier releases.
4. Exclude all previously selected titles from training shard 1. Replay the three successive 2,000-question slices from 1.2 (independent, post_freeze and fresh). For holdout_13, greedily take all remaining eligible questions in digest order from shard 1, then shard 0. Exclude all seven selected titles from every prior question, including those in this holdout. These remaining examples may have a different difficulty distribution. The official test split is unused.
5. For each question retain one gold and four distractors, once per gold. Shuffle with the original seed. The only inputs to `select_pair` are the question and the five shuffled notes. Neither source hashes nor earlier selections enter either policy. Count a refusal only for an empty decision. For strict mode, also reject any default release whose partial p-value exceeds 0.025. This gives the same decisions as scoring with `partial_alpha=0.025` because the cutoff is applied after ranking. Recalculate recall at that threshold over **all** complete pools. The two partial trials are dependent. Keep their costs out of the timing and token totals.
6. Report paired counts and warmed wall-clock times including text processing. Refusal divides refused negative pools by question count. Recall divides hits by twice that count. Precision includes all selected titles on both pools. Full pairs count positive pools where both titles were selected. Measure untruncated passage tokens using the same E5 tokenizer. These tests do not establish a minimum refusal rate for future queries.

Use the Python 3.12 public benchmark environment and model cache above. From the repository root, rebuild with the pinned scikit-learn version because the exporter reads its internal tree arrays. The exporter checks sampled predictions against scikit-learn. Inference needs only the installed wheel.

```sh
python -m pip install '.[public-bench]' scikit-learn==1.10.0 scipy==1.18.1 joblib==1.6.0 threadpoolctl==3.8.0
base=https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor
curl -fL "$base/train-00000-of-00002.parquet" -o .cache/train.parquet
curl -fL "$base/train-00001-of-00002.parquet" -o .cache/extra.parquet
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python benchmarks/train_pairs.py .cache/train.parquet .cache/hotpot.parquet .cache/rebuilt.json --extra .cache/extra.parquet
cmp .cache/rebuilt.json python/evidroute/pair_model.json
python benchmarks/eval_pairs.py .cache/hotpot.parquet --train .cache/train.parquet --extra .cache/extra.parquet > .cache/pairs.json
python benchmarks/frontier.py .cache/hotpot.parquet .cache/train.parquet .cache/extra.parquet
python benchmarks/frontier.py .cache/hotpot.parquet .cache/train.parquet .cache/extra.parquet --pooled --workers 8
```

Inspect counts in `.cache/pairs.json` before replacing `benchmarks/pairs.json`. The public report reads that separate artifact when rendered. The archived text timings include up to five concurrent evaluation processes, one per pool. Serial replay produces different timings. No raw dataset or downloaded model belongs in Git.

The first frontier command sweeps the fixed 1.5 model on the 1,067 remaining questions after evaluation. It varies only the partial cutoff, applies tied scores together and keeps the no-source gate fixed. With recall above 90%, at most 2,029/2,134 partial pools were refused (95.08%). With refusal above 98%, at most 1,721/2,134 complete-pool citations were recovered (80.65%). These post-hoc bounds describe this sample and were not used to set the defaults.

[Direct replay](frontier.json) also calls the two policies separately and checks the resulting counts against the archived replay. Each 95% percentile interval uses 10,000 bootstrap draws with seed 42, resampling questions as units to keep paired observations together. The strict refusal interval spans 97.75% to 98.83%, so new queries could miss the 98% target.

The [pooled sweep](pooled.json) uses the same procedure over the three 2,000-question slices and holdout_13. It checks both policies directly, preserving the original permutation seeds. With recall above 90%, the best refusal was 13,448/14,134 (95.15%). With refusal above 98%, the best recall was 11,286/14,134 (79.85%). The validation set and its overlapping slices are excluded. Varying this cutoff alone cannot meet both goals on this replay.

### Semantic pair verifier

[Setup and limits](../models/README.md) · [Adapter training](train_semantic.py) · [Replay](eval_semantic.py) · [Aggregate results](semantic.json)

Start with the files from the two-source protocol and the three pinned MiniLM files in the setup guide. The first pass uses all 46,302 fitting questions. For each labeled pair, remove one supporting title, alternating by index. Pair the survivor with the first distractor in the seeded digest order. For the second pass reverse the survivor, score its four distractor pairs using the original trees in full precision, and keep the hardest wrong pair only if it scores at least −4. This yields 13,505 training questions.

The third pass starts from the 1.6 adapter. For each of the original 46,302 fitting questions, score both single-support trials, each containing one correct note and four distractors. Keep the most plausible wrong pair containing the surviving source across both trials. Discard training cases with a best tree score below −6. Pair each remaining negative with the correct pair for the same question. This yields 38,257 matched examples, or 76,514 model inputs. The extra loss term `softplus(1 + negative_logit - positive_logit)` encourages a higher score for the complete pair. The final pass uses 256 tokens. Only training uses the matched examples. Inference has no previous pool, question history or stored source identifiers.

Freeze the six-layer MiniLM base. Train rank-12 updates on query, value, attention output and feed-forward output weights, plus the new binary head. Use AdamW, seed 42, and three learning-rate schedules on Apple MPS. Training a new adapter may produce different bytes on another device. Reproduction of the public scores uses the shipped, hash-pinned adapter. A separately trained artifact requires independent review and a new digest before deployment.

The 5,357 validation questions informed the choice of training pass, logit weight and two cutoffs. We kept the 0.60 logit weight after comparing candidates in the 0.25 to 2.0 range. For that weight we targeted at least 90.3% validation recall for the default and at least 98.35% validation refusal for strict mode, rounding the thresholds to a 0.05 grid in the conservative direction for each constraint. Freeze all three before replaying the 7,067 questions from the four previously reported slices. Use the original permutations and five documents per trial. The cross-encoder sees only the question and the current candidate pair. Count recall on complete pools and refusals on each of two partial pools. The evaluator batches up to 16 questions, including four trials per question. Bootstrap intervals resample whole questions. The two frontier fields in the JSON are post-hoc bounds for changing a single score threshold on the frozen model. They are not operating points selected for deployment. The replay excludes generation, token savings and latency claims.

```sh
python -m pip install '.[public-bench,semantic]'
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python benchmarks/eval_semantic.py .cache/hotpot.parquet .cache/train.parquet .cache/extra.parquet .cache/minilm models/relation.safetensors --device mps --workers 8
# Optional retraining on Apple MPS
python benchmarks/train_semantic.py .cache/hotpot.parquet .cache/train.parquet .cache/extra.parquet .cache/minilm .cache/rebuilt.safetensors
```

For [single-request latency](semantic_latency.json), run `python benchmarks/semantic_latency.py .cache/hotpot.parquet .cache/minilm models/relation.safetensors --device mps`. Use the original 120 development questions, each with the complete pool and one alternating partial pool. Exclude construction and six warm-ups. Report median and nearest-rank P99 in milliseconds across 240 decisions, including feature extraction, tokenization when needed and synchronous output. PyTorch uses four CPU threads.

### Batch comparison

The seeded workload compares complete Python return values. Rust uses eight Rayon threads. NumPy uses the single-thread settings above. The direct vectorized baseline reconstructs the projection. The optimized NumPy reference uses the same cached inverse triangular factor as Rust on these well-conditioned inputs. Rust also validates inputs and switches to direct residual evaluation near the span. The raw comparison includes copying, normalization and Python return conversion. The prepared comparison normalizes the query matrix once per implementation and reports preparation separately. Both paths recompute every dot product. All implementations must agree within 1e-10. The batch measures geometry only and excludes the text selector.


Run `python benchmarks/matrix.py` under the same thread settings to isolate the packed output path. Each implementation returns a float64 matrix with 1,024 rows and three columns. The five-source case matches the candidate count of the text selector. The 32-source case retains the original batch size. These timings cover a single fixed corpus per batch, after preparing the query matrix. The direct NumPy baseline explicitly materializes residual vectors. The optimized QR baseline computes their norms from coordinates. Compare both, as the faster baseline depends on the BLAS library and workload.

Run `python benchmarks/sparse.py` for a separate synthetic sparse workload. Each row has 16 active coordinates sampled without replacement. The optimized NumPy reference gathers the same coordinates and uses `einsum` before applying the cached QR transform. The dense reference computes every coordinate. All three paths return equivalent columns. Report both speed ratios separately. Warm timings exclude the one-time transpose of document coefficients and preparation of sparse queries.

The [equal-limit rerun](equal_threads.json) repeats `matrix.py` and `sparse.py` with all four thread settings above set to 8. Libraries may use fewer threads. This additional run keeps the same seed and input sizes.

Run `python benchmarks/dense.py` under the equal limits for [six dense batch sizes](dense.json). This uses the same 768-dimensional seeded float64 inputs and the same three-column outputs as the main matrix benchmark. Every measured call recomputes all query-to-document dot products. The thread settings are limits and actual use can vary with the backend.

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

## Cached scoring vs. NumPy

[Script](compare.py) · [Results](compare.json) · [Other operations](latency.json)

```sh
python -m pip install numpy==2.5.5
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/compare.py
python benchmarks/latency.py
python benchmarks/stress.py
```

The release build ran on macOS arm64 with CPython 3.12.14. The scoring comparison uses seed 2027, eight 768-dimensional passages and 64 rotating queries. Each implementation reuses a fitted basis, normalizes a query, computes the projection residual and returns the nearest index and signed cosine. The script checks index agreement and absolute errors before timing. Array inputs are float64. List timing includes conversion where needed. Each path gets 64 warm-ups.

| Input | Implementation | Calls | Median (µs) | p95 (µs) |
| --- | --- | ---: | ---: | ---: |
| Array | EvidRoute | 5,000 | 2.542 | 2.667 |
| Array | NumPy | 5,000 | 5.084 | 5.458 |
| List | EvidRoute | 5,000 | 4.834 | 5.000 |
| List | NumPy | 5,000 | 14.625 | 15.584 |
| List | Python | 512 | 245.500 | 264.375 |

Single-query timings include the Python call boundary. Batch operations, BLAS implementations and different input sizes may change the ordering. [Stress tests](stress.py) run five child processes. They fit the 128 × 8,192 boundary and require early rejection of 10,000 × 1,000 inputs before decomposition.

## Exact quote checks

[Script](judge.py) · [Paired results](judge.json)

```sh
python benchmarks/judge.py
python benchmarks/judge.py --local-qwen
```

The first command runs only the in-process Python helper. The second also uses an existing LM Studio server at `127.0.0.1:1234` with Qwen3.5-9B loaded as `minh-chung-qwen`. Both optional model scripts use temperature zero, reasoning off, no integrations and `store=false`. Use a trusted local server and check its logging policy.

Each of 12 synthetic English and Vietnamese units has an exact match and a one-digit alteration. Inputs are already in NFC. After one warm-up per method, two fixed-order passes yield 48 decisions. The timer covers request creation, loopback HTTP, inference and parsing for Qwen, or the local call for `verify_quotes`. Both methods got 48/48 correct. Repeat agreement describes these runs only. No external API billed either method. Hardware, electricity and server costs were unmeasured. This task tests string fidelity only.

## Source selection under missing evidence

[Script](transfer.py) · [Copy](transfer-copy.json) · [IDs](transfer-ids.json) · [Five full sources](transfer-five.json)

Use the E5 installation above and the pinned [Minh Chứng RAG](https://github.com/nhanlt2007/minh-chung-rag/tree/38fd20defa379b6780cb654dd153ccce5a78aacc) files. The script checks both SHA-256 digests. Omit `--local-qwen` for retrieval counts alone.

```sh
mkdir -p .cache
base=https://raw.githubusercontent.com/nhanlt2007/minh-chung-rag/38fd20defa379b6780cb654dd153ccce5a78aacc
curl -fL "$base/docs/corpus.json" -o .cache/corpus.json
curl -fL "$base/reports/challenge.json" -o .cache/challenge.json
for mode in copy ids five compact; do
    HF_HUB_OFFLINE=1 python benchmarks/transfer.py .cache --mode "$mode" --local-qwen
done
```

This study uses 43 Vietnamese ML notes, 16 answerable questions and eight unsupported questions from another project by the same author. The model either copies full excerpts or returns indices into an ordered source list. For IDs the library returns the original text. Success requires an exact reference set and all expected substrings in released text.

| Model task | All references retrieved | Released on answerable | Exact references + anchors | Released on unsupported |
| --- | ---: | ---: | ---: | ---: |
| Copy excerpts | 14/16 | 0/16 | 0/16 | 0/8 |
| Select excerpt IDs | 14/16 | 15/16 | 13/16 | 2/8 |
| Select IDs from five full sources | 16/16 | 14/16 | 13/16 | 2/8 |
| [Compact notes + stricter Qwen prompt](transfer-compact.json) | 16/16 | 14/16 | 14/16 | 0/8 |

Two temperature-zero runs of the opt-in [compact policy](../python/evidroute/vietnamese.py) produced identical totals. Qwen returned an empty array for all eight unsupported cases and for two supported ones. Blocked, malformed and failed responses never count as model abstentions. The development questions informed prompt and extraction choices. These results describe this model and dataset, without a statistical guarantee.

The compact mode starts with the strongest note. For comparisons it adds the top-five note covering the most new query terms, if any. It takes a contiguous sentence range from the first match through the last sentence contributing at least two new terms, falling back to the first sentence. Trimming can omit qualifications. The model must match the requested subgroup and experimental method. Across **all 24** questions, including abstentions, E5 counted **893 vs 4,685** source-text tokens (80.94% saved). This excludes prompts, JSON, generated tokens and embedding costs. The older modes retain their original prompts.

In copy mode the model abstained on four answerable questions and verification blocked the other 12. Index selection improves coverage but permits irrelevant selections. The evaluation measures source choice and anchor coverage. It cannot establish entailment, generalization to other domains or resistance to prompt injection.

Run `python benchmarks/dense.py --repeat` under those same limits to reproduce the [stability check](dense_repeats.json). Keys are sources × queries. Each of nine rounds uses the same input seed, five warm-ups and 100 timings per method. Divide the NumPy QR median by the Rust median within each round, then take the median of the nine ratios. The range shows observed timing variation on this machine.
