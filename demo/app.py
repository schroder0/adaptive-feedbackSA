"""Gradio demo: type a review and see how the adaptive controller (C4) routes it.

Needs a finished run (afsa all ...) for the chosen experiment / dataset / seed:
    python demo/app.py --exp configs/exp_main.yaml --dataset amazon --seed 0
    python demo/app.py --exp configs/exp_smoke.yaml --dataset toy --seed 0     # offline mock

Works with Gradio 4, 5 and 6 (theme/css moved from Blocks() to launch() in Gradio 6).
"""
from __future__ import annotations

import argparse
import html
import inspect

import gradio as gr

from afsa.config import load_experiment
from afsa.pipeline import Run

EXAMPLES = [
    "The product is excellent and I absolutely love it.",
    "The movie was not bad.",
    "The camera is excellent, but the battery is terrible.",
    "The design is beautiful, although the performance is disappointing.",
    "Great! Another update that completely ruined the app.",
    "The battery lasted only 4 hours, which is actually impressive for this device.",
]

# sentiment colours (work on light and dark backgrounds)
LABEL_COLORS = {
    "positive": "#16a34a", "joy": "#16a34a", "optimism": "#0d9488",
    "negative": "#dc2626", "anger": "#dc2626", "sadness": "#4f46e5",
    "neutral": "#64748b", "mixed": "#d97706",
}
PATTERN_COLORS = {
    "negation": "#e11d48", "contrast": "#2563eb", "mixed": "#d97706",
    "sarcasm": "#9333ea", "context": "#0d9488", "intensifier": "#ca8a04",
    "other": "#64748b", "generic": "#64748b",
}
PATTERN_HELP = {
    "negation": "words like not / never flip or weaken the opinion",
    "contrast": "but / although splits the review into two sides",
    "mixed": "clauses with opposite opinions",
    "sarcasm": "praise words next to a bad outcome",
    "context": "judged against an expectation (for the price...)",
    "intensifier": "barely / extremely change the strength",
}

CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto !important;}
#hero {padding: 26px 30px; border-radius: 18px; color: #fff;
  background: linear-gradient(120deg, #14304a 0%, #1b5e7a 55%, #1b9c85 100%);
  box-shadow: 0 10px 30px rgba(20,48,74,.25); margin-bottom: 6px;}
#hero h1 {margin: 0 0 6px; font-size: 28px; font-weight: 750; letter-spacing: -.3px; color: #fff;}
#hero p {margin: 0 0 14px; opacity: .88; font-size: 15px; color: #fff;}
#hero .chip {display: inline-block; padding: 4px 11px; margin: 0 6px 6px 0; border-radius: 999px;
  background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); font-size: 12.5px; color: #fff;}
#hero .chip b {font-weight: 650; color: #fff !important;}
#mockwarn {margin-top: 10px; font-size: 12.5px; padding: 7px 12px; border-radius: 10px;
  background: rgba(242,165,65,.18); border: 1px solid rgba(242,165,65,.55); color: #fff;}
#classify-btn {font-size: 16px !important; font-weight: 650 !important; min-height: 46px;}
.panel-title {font-size: 12px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
  color: var(--body-text-color-subdued); margin: 2px 0 10px;}
.res {display: flex; flex-direction: column; gap: 14px;}
.card {border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 16px 18px;
  background: var(--block-background-fill);}
.verdict {display: flex; align-items: center; gap: 16px; flex-wrap: wrap;}
.badge {font-size: 26px; font-weight: 750; padding: 8px 20px; border-radius: 12px; color: #fff;
  text-transform: capitalize; letter-spacing: -.2px;}
.verdict .meta {display: flex; flex-direction: column; gap: 3px; font-size: 14px; color: var(--body-text-color);}
.verdict .meta span {color: var(--body-text-color-subdued); font-size: 13px;}
.calls {margin-left: auto; text-align: center; padding: 6px 14px; border-radius: 12px;
  border: 1px solid var(--border-color-primary);}
.calls .n {font-size: 26px; font-weight: 750; line-height: 1.1;}
.calls .t {font-size: 11.5px; color: var(--body-text-color-subdued);}
.steps {display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 13px;}
.step {padding: 6px 12px; border-radius: 999px; border: 1px solid var(--border-color-primary);
  color: var(--body-text-color-subdued);}
.step.on {background: #1b5e7a; color: #fff; border-color: #1b5e7a;}
.step.refine.on {background: #e8604c; border-color: #e8604c;}
.step.accept.on {background: #1b9c85; border-color: #1b9c85;}
.arrow {color: var(--body-text-color-subdued);}
.meter {position: relative; height: 14px; border-radius: 999px; background: var(--border-color-primary); margin: 8px 0 22px;}
.meter .fill {height: 100%; border-radius: 999px;}
.meter .tau {position: absolute; top: -5px; width: 2px; height: 24px; background: var(--body-text-color);}
.meter .taulab {position: absolute; top: 21px; transform: translateX(-50%); font-size: 11.5px;
  color: var(--body-text-color-subdued); white-space: nowrap;}
.decision {font-size: 14px; color: var(--body-text-color);}
.decision b {font-weight: 700;}
.cols {display: grid; grid-template-columns: 1fr 1fr; gap: 14px;}
@media (max-width: 760px) {.cols {grid-template-columns: 1fr;}}
.bar {display: grid; grid-template-columns: 82px 1fr 48px; align-items: center; gap: 8px; margin: 7px 0; font-size: 13.5px;}
.bar .lab {text-transform: capitalize; color: var(--body-text-color);}
.bar .track {height: 10px; border-radius: 999px; background: var(--border-color-primary); overflow: hidden;}
.bar .track div {height: 100%; border-radius: 999px;}
.bar .val {text-align: right; font-variant-numeric: tabular-nums; color: var(--body-text-color-subdued);}
.bar.top .lab, .bar.top .val {font-weight: 700; color: var(--body-text-color);}
.pchip {display: inline-block; padding: 4px 11px; margin: 0 6px 6px 0; border-radius: 999px; font-size: 13px;
  font-weight: 600; color: #fff;}
.phelp {font-size: 12.5px; color: var(--body-text-color-subdued); margin: 2px 0 0; line-height: 1.5;}
.muted {color: var(--body-text-color-subdued); font-size: 13.5px;}
.outcome {display: inline-block; margin-top: 8px; padding: 5px 11px; border-radius: 8px; font-size: 13px; font-weight: 600; color: #fff;}
.empty {text-align: center; padding: 46px 20px; color: var(--body-text-color-subdued);
  border: 1.5px dashed var(--border-color-primary); border-radius: 14px; font-size: 15px;}
.empty b {display: block; font-size: 17px; color: var(--body-text-color); margin-bottom: 4px;}
"""

EMPTY = ('<div class="empty"><b>Type a review and press Classify</b>'
         'or pick one of the examples on the left.</div>')


def _color(label: str) -> str:
    return LABEL_COLORS.get(label.lower(), "#5b7fa6")


def _bars(probs: dict | None, title: str) -> str:
    if not probs:
        return (f'<div class="card"><div class="panel-title">{title}</div>'
                '<div class="muted">Not needed: the first answer was confident enough.</div></div>')
    top = max(probs, key=probs.get)
    rows = "".join(
        f'<div class="bar{" top" if k == top else ""}"><span class="lab">{html.escape(k)}</span>'
        f'<span class="track"><div style="width:{v * 100:.1f}%;background:{_color(k)}"></div></span>'
        f'<span class="val">{v * 100:.1f}%</span></div>'
        for k, v in sorted(probs.items(), key=lambda kv: -kv[1])
    )
    return f'<div class="card"><div class="panel-title">{title}</div>{rows}</div>'


def render(t) -> str:
    """Trace -> result panel HTML (pure function, no LLM needed)."""
    color = _color(t.final_pred)
    steps = [
        ('<span class="step on">Stage 1 · Feedback-ICL</span>'),
        ('<span class="step on">Confidence gate</span>'),
        (f'<span class="step refine{" on" if t.triggered else ""}">Targeted refinement</span>'
         if t.triggered else '<span class="step accept on">Accept</span>'),
        f'<span class="step on" style="background:{color};border-color:{color}">Final</span>',
    ]
    pipeline = '<span class="arrow">&rarr;</span>'.join(steps)

    pct = max(0.0, min(1.0, t.confidence)) * 100
    tau = max(0.0, min(1.0, t.tau)) * 100
    meter_col = "#e8604c" if t.triggered else "#1b9c85"
    verdict = ("below" if t.triggered else "at or above")
    action = ("a second, targeted call was made" if t.triggered else "the first answer was accepted")

    if t.patterns:
        chips = "".join(f'<span class="pchip" style="background:{PATTERN_COLORS.get(p, "#64748b")}">'
                        f'{html.escape(p)}</span>' for p in t.patterns)
        helps = "<br>".join(f"<b>{p}</b>: {PATTERN_HELP[p]}" for p in t.patterns if p in PATTERN_HELP)
        patterns = f'{chips}<div class="phelp">{helps}</div>'
    else:
        patterns = '<div class="muted">None detected: plain wording.</div>'

    if t.triggered:
        routes = ", ".join(t.routes or [])
        if t.reverted:
            outcome = ('<span class="outcome" style="background:#d97706">'
                       f'Reverted to “{html.escape(t.stage1_pred)}”: refinement was less sure</span>')
        elif t.refined_pred != t.stage1_pred:
            outcome = ('<span class="outcome" style="background:#1b9c85">'
                       f'Changed {html.escape(t.stage1_pred)} &rarr; {html.escape(t.refined_pred)}</span>')
        else:
            outcome = ('<span class="outcome" style="background:#5b7fa6">'
                       'Refinement confirmed the first answer</span>')
        refine_info = f'<div class="muted">Route used: <b>{html.escape(routes)}</b></div>{outcome}'
    else:
        refine_info = '<div class="muted">Skipped: no extra cost for this review.</div>'

    return f"""
<div class="res">
  <div class="card verdict">
    <span class="badge" style="background:{color}">{html.escape(t.final_pred)}</span>
    <div class="meta">Final sentiment<span>first answer: {html.escape(t.stage1_pred)} · {t.latency_s * 1000:.0f} ms</span></div>
    <div class="calls"><div class="n">{t.calls}</div><div class="t">LLM call{"s" if t.calls > 1 else ""}</div></div>
  </div>
  <div class="card"><div class="panel-title">Routing path</div><div class="steps">{pipeline}</div></div>
  <div class="card">
    <div class="panel-title">Confidence gate</div>
    <div class="meter"><div class="fill" style="width:{pct:.1f}%;background:{meter_col}"></div>
      <div class="tau" style="left:{tau:.1f}%"></div><div class="taulab" style="left:{tau:.1f}%">τ = {t.tau:.3f}</div></div>
    <div class="decision">Confidence <b>{t.confidence:.3f}</b> is {verdict} the threshold, so {action}.</div>
  </div>
  <div class="cols">
    {_bars(t.stage1_probs, "Stage-1 probabilities")}
    {_bars(t.refined_probs, "After refinement")}
  </div>
  <div class="cols">
    <div class="card"><div class="panel-title">Detected patterns</div>{patterns}</div>
    <div class="card"><div class="panel-title">Refinement</div>{refine_info}</div>
  </div>
</div>"""


def build(exp: str, dataset: str, seed: int, condition: str):
    run = Run(load_experiment(exp), dataset, seed)
    ctrl = run.online_controller(condition)
    model = run.cfg["model"].get("model_name", "?")
    is_mock = run.cfg["model"].get("backend") == "mock"

    def classify(text: str):
        if not text or not text.strip():
            return EMPTY, "", ""
        t = ctrl(text.strip())
        return render(t), t.stage1_prompt, t.refine_prompt or "(no refinement prompt: the gate accepted the first answer)"

    warn = ('<div id="mockwarn">Offline mock model: this shows the routing logic, '
            'not real model accuracy.</div>' if is_mock else "")
    hero = f"""
<div id="hero">
  <h1>Confidence-Aware Adaptive Feedback</h1>
  <p>LLM sentiment analysis that reconsiders a prediction only when it is unsure, with feedback aimed at the likely mistake.</p>
  <span class="chip">model <b>{html.escape(model)}</b></span>
  <span class="chip">dataset <b>{html.escape(dataset)}</b></span>
  <span class="chip">seed <b>{seed}</b></span>
  <span class="chip">condition <b>{html.escape(condition)}</b></span>
  <span class="chip">τ <b>{ctrl.tau:.3f}</b></span>
  <span class="chip">labels <b>{html.escape(", ".join(run.spec.labels))}</b></span>
  {warn}
</div>"""

    theme = gr.themes.Soft(primary_hue="teal", secondary_hue="orange", neutral_hue="slate",
                           radius_size="lg", font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "sans-serif"])
    style_in_blocks = "css" in inspect.signature(gr.Blocks.__init__).parameters  # Gradio < 6
    blocks_kw = {"theme": theme, "css": CSS} if style_in_blocks else {}

    with gr.Blocks(title="Adaptive Feedback · Sentiment", **blocks_kw) as demo:
        gr.HTML(hero)
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=320):
                inp = gr.Textbox(label="Review", lines=6, placeholder="Paste or type a product or movie review...")
                with gr.Row():
                    clear = gr.Button("Clear", variant="secondary", scale=1)
                    btn = gr.Button("Classify", variant="primary", scale=3, elem_id="classify-btn")
                gr.Examples(EXAMPLES, inp, label="Try a tricky example")
                with gr.Accordion("How it works", open=False):
                    gr.Markdown(
                        "1. **Stage 1** asks the LLM with the base paper's Feedback-ICL prompt "
                        "and reads its probability for every label.\n"
                        "2. **Confidence gate**: if the calibrated confidence is at least **τ**, "
                        "the answer is accepted (1 call).\n"
                        "3. Otherwise a **pattern detector** looks for negation, contrast, mixed opinions, "
                        "sarcasm or context, and a **targeted refinement** prompt is sent with similar past "
                        "mistakes (2 calls).\n"
                        "4. A **revert rule** keeps the first answer if the refined one is less sure.")
            with gr.Column(scale=7, min_width=360):
                out = gr.HTML(EMPTY)
        with gr.Accordion("Show the exact prompts sent to the LLM", open=False):
            with gr.Row():
                p1 = gr.Textbox(label="Stage-1 prompt (Feedback-ICL)", lines=16, max_lines=30)
                p2 = gr.Textbox(label="Refinement prompt", lines=16, max_lines=30)

        btn.click(classify, inp, [out, p1, p2])
        inp.submit(classify, inp, [out, p1, p2])
        clear.click(lambda: ("", EMPTY, "", ""), None, [inp, out, p1, p2])

    demo._afsa_launch_kw = {} if style_in_blocks else {"theme": theme, "css": CSS}
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="configs/exp_main.yaml")
    ap.add_argument("--dataset", default="amazon")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--condition", default="C4")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args()
    demo = build(a.exp, a.dataset, a.seed, a.condition)
    demo.launch(share=a.share, server_port=a.port, **demo._afsa_launch_kw)
