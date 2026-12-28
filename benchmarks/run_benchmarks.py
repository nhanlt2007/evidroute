"""Offline by default. Pass --hotpot to run real E5 and BGE locally."""

import argparse
import json
import math
import platform
import time
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

import numpy as np
from batch import batch
from eval_public import CAL, TEST, public
from evidroute import ConformalGuard, Evidence
from matrix import compare
from sparse import run as sparse_run

HERE = Path(__file__).resolve().parent


def offline():
    """Seeded geometry fixture for CI. No fake neural or public-dataset scores."""
    rng = np.random.default_rng(71)
    out = []
    for i in range(CAL + TEST):
        q = rng.normal(size=64)
        q /= np.linalg.norm(q)
        for positive in [False] if i < CAL else [False, True]:
            docs = rng.normal(size=(5, 64))
            docs /= np.linalg.norm(docs, axis=1, keepdims=True)
            gold = set()
            if positive:
                gold = set(rng.choice(5, 2, replace=False).tolist())
                for j in gold:
                    docs[j] += q
                    docs[j] /= np.linalg.norm(docs[j])
            out.append((q, docs, rng.integers(10, 100, size=5), gold, None, None))
    return out


def select(query, docs, guard):
    space = Evidence(docs)
    if guard.check(space, query).abstain:
        return []
    return np.argsort(-(docs @ query), kind="stable")[:2].tolist()


def evaluate(cases):
    if len(cases) != CAL + 2 * TEST or any(c[3] for c in cases[:CAL]):
        raise ValueError("invalid calibration split")
    if sum(bool(c[3]) for c in cases[CAL:]) != TEST:
        raise ValueError("expected paired evaluation")
    null = [Evidence(d).score(q) for q, d, *_ in cases[:CAL]]
    guard = ConformalGuard(null)
    neural = cases[0][4] is not None
    if neural:
        scores = [max(c[4]) for c in cases[:CAL]]
    results = {}

    def record(name, indices, elapsed, gold, lengths):
        if len(indices) != len(set(indices)) or any(i < 0 or i >= 5 for i in indices):
            raise ValueError("invalid prediction")
        row = results.setdefault(
            name,
            dict(
                rejected=0,
                answerable_released=0,
                hits=0,
                cited=0,
                required=0,
                used=0,
                total=0,
                times=[],
            ),
        )
        row["times"].append(elapsed)
        row["rejected"] += int(not gold and not indices)
        row["answerable_released"] += int(bool(gold) and bool(indices))
        row["hits"] += len(gold.intersection(indices))
        row["cited"] += len(indices)
        row["required"] += len(gold)
        row["used"] += sum(int(lengths[k]) for k in indices)
        row["total"] += int(lengths.sum())

    for q, d, lengths, gold, logits, cost in cases[CAL:]:
        start = time.perf_counter_ns()
        base = np.argsort(-(d @ q), kind="stable").tolist()
        record("RAG · all five", base, (time.perf_counter_ns() - start) / 1e3, gold, lengths)
        start = time.perf_counter_ns()
        predicted = select(q, d, guard)
        record(
            "EvidRoute · geometry",
            predicted,
            (time.perf_counter_ns() - start) / 1e3,
            gold,
            lengths,
        )
        if neural:
            start = time.perf_counter_ns()
            top = np.argsort(-logits, kind="stable")[:2].tolist()
            ranked = (time.perf_counter_ns() - start) / 1e3
            record("BGE · top two", top, cost + ranked, gold, lengths)
            start = time.perf_counter_ns()
            p = (1 + sum(s >= max(logits) for s in scores)) / (1 + CAL)
            accepted = top if p <= 0.05 else []
            record(
                "BGE + null calibration",
                accepted,
                cost + ranked + (time.perf_counter_ns() - start) / 1e3,
                gold,
                lengths,
            )
    for row in results.values():
        times = sorted(row.pop("times"))
        row["p50"], row["p99"] = [
            round(times[math.ceil(len(times) * f) - 1], 3) for f in (0.50, 0.99)
        ]
    return results


def report(rows, speed, device):
    live = "BGE · top two" in rows
    title = (
        "HotpotQA · distractor validation"
        if live
        else "Synthetic CI fixture · no neural inference"
    )
    out = [
        f"# EvidRoute {version('evidroute')} · {title}",
        "",
        f"{CAL} unsupported calibration cases. {TEST} disjoint test questions, each evaluated with and without the two labeled sources. α = 0.05.",
        "",
        "| Policy | Abstain on unsupported | Answerable released | Citation precision | Citation recall | Context saved | P50 µs | P99 µs |",
        "| :-- | --: | --: | --: | --: | --: | --: | --: |",
    ]

    def pct(n, d):
        return f"{Decimal(100 * n) / d:.2f}%" if d else "n/a"

    for name, r in rows.items():
        out.append(
            f"| {name} | {pct(r['rejected'], TEST)} | {r['answerable_released']}/{TEST} | {pct(r['hits'], r['cited'])} | {pct(r['hits'], r['required'])} | {pct(r['total'] - r['used'], r['total'])} | {r['p50']} | {r['p99']} |"
        )
    if live:
        ratio = rows["BGE · top two"]["p50"] / rows["EvidRoute · geometry"]["p50"]
        out += [
            "",
            f"BGE median time / EvidRoute median time = **{ratio:.2f}×**. E5 vectors are cached for all policies. BGE adds pair tokenization and cross-encoder inference on {device.upper()}. EvidRoute includes fitting the five-vector basis and applying the guard.",
            "",
            "This is a paired evidence-selection test. Gold titles define support. Removing them creates synthetic negatives that may contain alternative evidence. Every selected title counts as a citation, including on negatives. Abstentions reduce recall. Savings count E5 passage tokens across all cases, including rejected requests. No answer generation is measured.",
            "",
            "[Protocol](README.md#public-evaluation) · [Counts and environment](results.json)",
        ]
        out += [
            "",
            "## Two-source text selector",
            "",
            "Separate run from [pairs.json](pairs.json). Five English title/body passages per pool. Validation includes the original and diagnostic subsets and informed the choice of α = 0.015. The independent, post_freeze and fresh groups use separate ranges of a second shard. The partial-evidence cutoff is 0.076. The 1.3 holdout uses remaining title-disjoint questions. P50 and P99 include parsing and scoring, excluding the first model load.",
            "",
            "| Pool | Refusal | Precision | Recall | Both sources | Context saved | P50 µs | P99 µs |",
            "| :-- | --: | --: | --: | --: | --: | --: | --: |",
        ]
        counts = json.loads((HERE / "pairs.json").read_text(encoding="utf8"))
        for name, r in counts.items():
            n = r["queries"]
            out.append(
                f"| {name} | {pct(r['refused'], n)} | {pct(r['hits'], r['cited'])} | {pct(r['hits'], 2 * n)} | {r['full_pairs']}/{n} | {pct(r['total'] - r['used'], r['total'])} | {r['p50_us']} | {r['p99_us']} |"
            )
        out += [
            "",
            "### One missing source",
            "",
            "Each question runs twice, each time with one gold title and four distractors. Both policies receive only the question and five current notes. Neither uses a prior selection. Recall uses complete pools. Each pair of columns belongs to a single operating point.",
            "",
            "| Pool | Partial trials | Refusal · 0.076 | Recall · 0.076 | Refusal · 0.025 | Recall · 0.025 |",
            "| :-- | --: | --: | --: | --: | --: |",
        ]
        groups = ("independent", "post_freeze", "fresh", "holdout_13")
        pooled = {
            key: sum(counts[name][key] for name in groups)
            for key in ("queries", "partial_refusals", "hits", "strict_refusals", "strict_hits")
        }
        for name, r in [*counts.items(), ("Pooled · last four", pooled)]:
            total = 2 * r["queries"]
            out.append(
                f"| {name} | {total} | {pct(r['partial_refusals'], total)} | {pct(r['hits'], total)} | {pct(r['strict_refusals'], total)} | {pct(r['strict_hits'], total)} |"
            )
        out += [
            "",
            "Token totals and timings exclude partial trials. The strict replay tightens only the partial cutoff and keeps the complete-pool denominator unchanged. The independent, post_freeze and fresh slices appeared in 1.2. See the [sampling protocol](README.md#two-source-text-selector).",
        ]
        semantic = json.loads((HERE / "semantic.json").read_text(encoding="utf8"))
        out += [
            "",
            "### Optional semantic verifier",
            "",
            "The local MiniLM adapter scores shortlisted pairs. Both operating points use the same five current notes. Score cutoffs were chosen on validation. The pooled replay excludes validation. See [counts and intervals](semantic.json) and [training details](README.md#semantic-pair-verifier).",
            "",
            "| Slice | Setting | Cutoff | Missing one · refusal | Both present · recall | Both missing · refusal |",
            "| :-- | :-- | --: | --: | --: | --: |",
        ]
        for name in ("validation", "pooled"):
            total = semantic[name]["denominator"]
            for mode in ("default", "strict"):
                values = semantic[name][mode]
                out.append(
                    f"| {name} | {mode} | {values['cutoff']} | {pct(values['refusal'], total)} | {pct(values['recall'], total)} | {pct(values['both_missing'], total // 2)} |"
                )
    else:
        out += [
            "",
            "Random unit vectors and simulated lengths exercise the metric code. No public results are inferred from this fixture.",
        ]
    out += [
        "",
        "## Batch scoring",
        "",
        "1,024 float64 queries × 768 dimensions, 32 cached sources. Times cover a whole batch including Python conversion. Five warm-ups and 100 timed batches per implementation.",
        "",
        "| Implementation | P50 µs | P99 µs | P50 / Rust |",
        "| :-- | --: | --: | --: |",
    ]
    for key in ("numpy_loop", "numpy_batch", "numpy_qr", "rust"):
        p, t = speed[key]
        out.append(f"| {key} | {p} | {t} | {p / speed['rust'][0]:.2f}× |")
    out += [
        "",
        "### Reusing a fixed query matrix",
        "",
        "Prepare once per input, then rescore against compatible corpora. Both prepared implementations normalize in advance. Each call still computes all projections and nearest sources. No result cache.",
        "",
        "| Phase | Rust P50 / P99 µs | NumPy QR P50 / P99 µs | NumPy / Rust P50 |",
        "| :-- | --: | --: | --: |",
    ]
    for phase in ("prepare", "prepared"):
        rp, rt = speed[f"rust_{phase}"]
        np50, np99 = speed[f"numpy_{phase}"]
        out.append(f"| {phase} | {rp} / {rt} | {np50} / {np99} | {np50 / rp:.2f}× |")
    out += [
        "",
        "Additional prepared baselines use the same pre-normalized queries and reconstruct the projection directly.",
        "",
        "| Prepared implementation | P50 µs | P99 µs | P50 / Rust |",
        "| :-- | --: | --: | --: |",
    ]
    for key in ("numpy_loop_prepared", "numpy_batch_prepared", "numpy_prepared", "rust_prepared"):
        p, t = speed[key]
        out.append(f"| {key} | {p} | {t} | {p / speed['rust_prepared'][0]:.2f}× |")
    if "matrix" in speed:
        out += [
            "",
            "### Prepared matrix output",
            "",
            "1,024 normalized queries × 768 dimensions. Float64 in and out. The Rust timer includes converting the read-only result to a NumPy view. Both NumPy baselines return the same three columns. Each run checks absolute error ≤ 1e-10. Source fitting, query normalization and text selection are excluded.",
            "",
            "| Sources | Rust P50 / P99 µs | Direct NumPy P50 / P99 µs | NumPy QR P50 / P99 µs | Direct / Rust | QR / Rust |",
            "| :-- | --: | --: | --: | --: | --: |",
        ]
        for n, timings in speed["matrix"].items():
            rust, direct, qr = (timings[k] for k in ("rust", "direct", "qr"))
            out.append(
                f"| {n} | {rust[0]} / {rust[1]} | {direct[0]} / {direct[1]} | {qr[0]} / {qr[1]} | {direct[0] / rust[0]:.2f}× | {qr[0] / rust[0]:.2f}× |"
            )
    if "sparse" in speed:
        out += [
            "",
            "### Prepared sparse queries",
            "",
            "1,024 queries with 16 nonzero coordinates each. Each implementation reuses normalized queries and a fitted space. Warm timings exclude construction of feature tables and sparse indices. Both NumPy paths reuse QR. The sparse reference gathers only active features. Timings are P50 in µs per batch.",
            "",
            "| Sources × dimensions | Rust | Dense QR | Sparse QR | vs dense QR | vs sparse QR |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for shape, times in speed["sparse"].items():
            r, d, g = (times[key][0] for key in ("rust", "dense_qr", "sparse_qr"))
            out.append(f"| {shape} | {r} | {d} | {g} | {d / r:.2f}× | {g / r:.2f}× |")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hotpot", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--write", action="store_true", help="Save a real public run only")
    args = parser.parse_args()
    if args.write and not args.hotpot:
        parser.error("synthetic runs cannot replace public results")
    cases = public(args.hotpot, args.device) if args.hotpot else offline()
    rows = evaluate(cases)
    speed = batch()
    speed["matrix"] = {str(n): compare(n) for n in (5, 32)}
    if args.hotpot:
        speed["sparse"] = sparse_run()
    rendered = report(rows, speed, args.device)
    print(rendered)
    if args.write:
        info = dict(
            python=platform.python_version(),
            system=platform.system(),
            arch=platform.machine(),
            device=args.device,
            packages={
                k: version(k)
                for k in ("evidroute", "torch", "transformers", "numpy", "pyarrow", "tokenizers")
            },
        )
        (HERE / "results.json").write_text(
            json.dumps(dict(environment=info, rows=rows, batch=speed), indent=2) + "\n",
            encoding="utf-8",
        )
        (HERE / "RESULTS.md").write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
