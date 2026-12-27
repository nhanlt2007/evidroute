"""Gradio demo using fixed, public transit notes and a tiny local encoder."""

import os
from importlib.metadata import version

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
from evidroute.demo import EXAMPLES, POLICY, SOURCES, inspect_question
from packaging.version import Version

if Version(version("pillow")) < Version("13.1.0.dev0"):
    raise RuntimeError("Install the patched Pillow build in examples/demo-requirements.txt")


def check(question):
    try:
        d, answer = inspect_question(question)
    except ValueError as exc:
        return "Check input", str(exc), "—", "—"
    return d.state, answer, f"{d.p_value:.3f}", f"{d.energy:.3f}"


STYLE = """
.gradio-container {max-width: 1000px !important; margin:auto}
#hero {background:#231f1d; padding:32px; border-radius:16px; margin-bottom:12px}
#hero h1 {font-size:clamp(2rem,6vw,3.7rem);letter-spacing:-.045em;color:#fff4da;}
#hero p {color:#ffc4a3; margin:0; line-height:1.55}
#hero small {color:#ff996a;letter-spacing:.14em;font-weight:600}
#run {background:#a73b18;color:white;border:none;min-height:46px}
"""
initial = check(EXAMPLES[0])
with gr.Blocks(title="EvidRoute · Transit desk", analytics_enabled=False) as demo:
    gr.HTML(
        '<div id="hero"><small>EVIDROUTE &nbsp; / &nbsp; LOCAL LAB 01</small>'
        "<h1>Is there enough evidence?</h1><p>Ask the transit desk about a fare. "
        "Then add a discount the sources never mention.</p></div>"
    )
    with gr.Row():
        with gr.Column(scale=3):
            question = gr.Textbox(label="Question", value=EXAMPLES[0], max_lines=3)
            run = gr.Button("Check evidence →", elem_id="run")
            gr.Examples(examples=list(EXAMPLES), inputs=question, cache_examples=False)
        with gr.Column(scale=3):
            state = gr.Textbox(label="Decision", value=initial[0], interactive=False)
            answer = gr.Textbox(
                label="Source text or abstention", value=initial[1], lines=2, interactive=False
            )
            with gr.Row():
                p = gr.Textbox(label="Null p-value", value=initial[2], interactive=False)
                e = gr.Textbox(label="Projected energy", value=initial[3], interactive=False)
            gr.Markdown(
                f"Require **p ≤ 0.05** and **energy > {POLICY.energy_floor:.3f}**. A p-value is not factual confidence."
            )
    with gr.Accordion("The three authorized sources", open=True):
        gr.Markdown("\n".join(f"- **{key}** — {value}" for key, value in SOURCES))
    gr.Markdown(
        "Toy lexical encoder · 24 synthetic calibration examples · No model calls. Public demos receive your input. Use invented data only."
    )
    for event in (run.click, question.submit):
        event(check, question, [state, answer, p, e], api_name=False)


if __name__ == "__main__":
    demo.launch(css=STYLE, share=False, show_error=False)
