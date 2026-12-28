# EvidRoute

Check whether a retrieval pipeline has enough evidence before calling a language model. EvidRoute runs locally and exposes a Rust core through Python. The base package has no required Python runtime dependencies.

## Try it

Use CPython 3.10 or newer. Building from source requires a stable Rust toolchain and a native linker.

```sh
python -m pip install evidroute==1.7.0
```

```python
from evidroute.demo import POLICY, SPACE, embed
for query in ("Day ticket price?", "Weekend ferry timetable?"):
    decision = POLICY.check(SPACE, embed(query))
    print(query, decision.state, decision.source)
    # Supported 0 for the ticket, NoEvidence None for the ferry
```

This example uses a toy encoder and three notes. Calibrate your own policy on unsupported queries from your application.

## Checking two sources

The optional English semantic selector reads five current notes, scores candidate pairs with trees and MiniLM, and can abstain without consulting retrieval history. On 7,067 HotpotQA questions, it rejected 95.54% of incomplete pools and recovered 91.84% of gold titles in complete pools. Strict mode measured 98.17% and 81.43% respectively. These metrics describe source selection. Generated answers still need separate verification.

The semantic example uses Python 3.12, optional dependencies, a separately downloaded base model and the adapter in the repository. [Model setup](https://github.com/nhanlt2007/evidroute/blob/v1.7.0/models/README.md) · [Evaluation](https://github.com/nhanlt2007/evidroute/blob/v1.7.0/benchmarks/semantic.json) · [API](https://github.com/nhanlt2007/evidroute/blob/v1.7.0/docs/api.md) · [Security](https://github.com/nhanlt2007/evidroute/blob/v1.7.0/SECURITY.md)
