# Local pair verification

This optional English cross-encoder checks how two notes support the same question. Use it for two-hop selection from exactly five authorized notes. The ordinary `select_pair` continues to work without machine-learning dependencies.

## Install from a checkout

Use Python 3.12 for the pinned optional packages. Run these commands from the repository root. The adapter lives in this checkout. The wheel includes the API, and the base weights stay outside Git.

```sh
python -m pip install '.[semantic]'
mkdir -p .cache/minilm
base=https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a
for file in config.json tokenizer.json model.safetensors
do
    curl --fail --location "$base/$file" --output ".cache/minilm/$file" || exit 1
done
python examples/verify_relation.py .cache/minilm models/relation.safetensors
```

All four input files are checked by size and SHA-256 before their respective parsers run. Inference does not download files or contact an API. Point the constructor only at trusted local paths.

```python
from evidroute.semantic import SemanticSelector
from examples.verify_relation import NOTES, QUESTION

selector = SemanticSelector(".cache/minilm", "models/relation.safetensors")
result = selector.select_pair(QUESTION, NOTES, strict=True)
print(result.indices)  # (0, 1)
```

## What the decision means

The existing trees shortlist up to two of ten possible pairs. Pairs with tied tree scores, scores at or below −6 or no shared content word with the question are excluded. The verifier sorts the two notes by text before encoding, then returns indices in the caller's order. It scores up to 48 question tokens and divides the rest of a 256-token input equally between the two title and passage prefixes. Evidence later in the text may be missed. Literal padding or segment control IDs trigger abstention.

The margin is the tree score plus 0.60 times the MiniLM logit. The default requires a unique best margin above 0.35. Strict mode requires a margin above 2.50. Scores are ranking signals. They have no calibrated probability interpretation. Ties at the final maximum and non-finite scores produce empty indices. Loading errors propagate to the caller. Do not silently fall back to a less restrictive policy.

The model is stateless across requests. A missed source can still cause a false release. The evaluation uses English Wikipedia articles. Recheck thresholds on your own domain and hardware, especially for scores close to a boundary. The optional encoder adds computation to the text selector. The Rust QR benchmark measures a separate geometry operation.

## Upgrading from 1.6

Install the matching 1.7 API and adapter together. The previous weight file will fail the new digest check. The new pass compares each complete pair with a near miss for the same question. During inference, the selector only sees the five current notes, and scores shortlisted pairs independently. It never looks up a prior selection.

## Model provenance

- Frozen base [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a), Apache-2.0. This repository distributes the new adapter and classification head only.
- [relation.safetensors](relation.safetensors) contains the numeric rank-12 updates and a new classifier trained on English HotpotQA pairs. The input examples, documents and base weights are excluded.
- [Training and evaluation](../benchmarks/README.md#semantic-pair-verifier) · [Replay counts](../benchmarks/semantic.json) · [Security](../SECURITY.md)
