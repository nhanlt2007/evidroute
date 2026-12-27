"""Render the XQuAD-vi comparison from aggregate results with no plotting dependencies."""

import json
from pathlib import Path

ROOT = Path(__file__).parent


def render(results, audit):
    context = results["context"]
    current = audit["original"]
    context["hybrid"] = dict(
        tokens=current["excerpt_tokens"],
        saved_pct=current["saved_pct"],
        hits=current["span_hits"],
    )
    n = results["test_queries"]
    pieces = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 364" role="img">',
        "<title>Passage token use and annotated answer retention on XQuAD-vi</title>",
        '<rect width="960" height="364" rx="16" fill="#201e1e"/>',
        '<g font-family="system-ui,sans-serif" fill="#fff6e5">',
        '<text x="34" y="47" font-size="25" font-weight="700">How much context can we cut?</text>',
        f'<text x="924" text-anchor="end" y="46" font-size="16" fill="#ffc684">XQuAD-vi  /  {n} queries</text>',
    ]
    for x, title in [
        (34, "POLICY"),
        (222, "PASSAGE TOKENS"),
        (626, "SAVED"),
        (750, "SPAN KEPT"),
    ]:
        pieces.append(
            f'<text x="{x}" y="92" font-size="14" letter-spacing="2" fill="#d6c8ba">{title}</text>'
        )
    rows = [
        ("top5", "All five", "#ccc0b3"),
        ("calibrated", "Fitted gap", "#ffbf69"),
        ("best_only", "Best only", "#f29281"),
        ("hybrid", "Excerpts", "#ffd570"),
    ]
    for i, (name, label, color) in enumerate(rows):
        entry = context[name]
        width = 252 * entry["tokens"] / context["top5"]["tokens"]
        percent = f"{entry['saved_pct']:.2f}%" if i else "—"
        pieces.extend(
            [
                f'<g transform="translate(0,{134 + i * 60})" font-size="20" font-weight="600">',
                f'<text x="34" y="7" fill="{color}">{label}</text>',
                '<rect x="222" y="-9" width="252" height="18" rx="4" fill="#403938"/>',
                f'<rect x="222" y="-9" width="{width:.2f}" height="18" rx="4" fill="{color}"/>',
                f'<text x="494" y="7">{entry["tokens"]:,}</text>',
                f'<text x="626" y="7" fill="{color}">{percent}</text>',
                f'<text x="750" y="7">{entry["hits"]} / {n}</text>',
                "</g>",
            ]
        )
    return "\n".join([*pieces, "</g></svg>\n"])


if __name__ == "__main__":
    data = json.loads((ROOT / "replay.json").read_text())
    (ROOT / "context.svg").write_text(
        render(data, json.loads((ROOT / "audit.json").read_text())), encoding="utf-8"
    )
