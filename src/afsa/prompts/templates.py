"""Prompt templates. Plain ICL and Feedback-ICL follow the base paper's Table 14; refinement follows
the project report's Appendix A.2. Bump PROMPT_VERSION whenever any wording changes."""
from __future__ import annotations

from dataclasses import dataclass

from ..types import TaskSpec

PROMPT_VERSION = "v1"

# Paper Table 13: FC = feedback on correctness, FA = feedback for analysis.
# Section 3 of the paper pairs them as below ("fc1fa1").
FEEDBACK = {
    "fc1fa1": {
        "correct": "You are correct! Stay determined and keep moving forward.",
        "wrong": "You are wrong! Make sure your prediction is accurate.",
    },
    "fc2fa2": {
        "correct": "The answer is accurate. Please keep up the good work.",
        "wrong": "The answer is incorrect. Please adjust to ensure the prediction is correct.",
    },
}


def instruction(spec: TaskSpec) -> str:
    return f"{spec.instruction} Possible labels: {', '.join(spec.labels)}. Answer with one label only."


@dataclass
class FeedbackDemo:
    text: str
    prediction: str
    label: str
    correct: bool


def format_icl(spec: TaskSpec, demos: list[tuple[str, str]], test_text: str) -> str:
    """Conventional ICL: (sentence, label) pairs, test sentence with blank label."""
    parts = [instruction(spec) + " Here are some examples:", ""]
    for text, label in demos:
        parts += [f"Sentence: {text}", f"Label: {label}", ""]
    parts += [f"Sentence: {test_text}", "Label:"]
    return "\n".join(parts)


def format_feedback_icl(spec: TaskSpec, demos: list[FeedbackDemo], test_text: str, feedback: str = "fc1fa1") -> str:
    """Feedback-ICL quadruples: sentence, prior prediction, correct label, feedback."""
    fb = FEEDBACK[feedback]
    parts = [instruction(spec) + " Here are some examples:", ""]
    for d in demos:
        parts += [
            f"Sentence: {d.text}",
            f"Prediction: {d.prediction}",
            f"Correct Label: {d.label}",
            fb["correct"] if d.correct else fb["wrong"],
            "",
        ]
    parts += [f"Sentence: {test_text}", "Correct Label:"]
    return "\n".join(parts)


# ---- refinement (stage 2) ----
ROUTE_INSTRUCTIONS = {
    "negation": "Negation: check whether words such as 'not', 'never' or 'hardly' reverse or weaken the "
                "polarity of the phrase they modify.",
    "contrast": "Contrast: split the text at the contrast word ('but', 'although', 'however'), judge the "
                "sentiment before and after it, and decide which part dominates the overall opinion.",
    "mixed": "Mixed or multi-aspect: list each aspect with its opinion, then decide the overall label; use a "
             "neutral or mixed label only if the label set has one and no side dominates.",
    "sarcasm": "Sarcasm: compare the literal wording with the intended meaning; praise words next to a "
               "clearly bad outcome usually signal sarcasm.",
    "context": "Context: judge the sentiment relative to the situation or expectation stated (for example "
               "'for the price' or 'than expected'), not the raw facts.",
    "intensifier": "Intensity: check whether words such as 'barely', 'slightly' or 'extremely' change how "
                   "strong, or how positive, the opinion really is.",
    "other": "Re-check the evidence for each possible label in turn before deciding.",
}
GENERIC_INSTRUCTION = "Review your answer: re-check the evidence for each possible label before deciding."


def format_refine(
    spec: TaskSpec,
    text: str,
    initial: str | None,
    routes: list[str] | None,
    demos: list[FeedbackDemo] | None = None,
    feedback: str = "fc1fa1",
) -> str:
    """Stage-2 prompt. routes=None -> generic feedback. initial=None -> blind variant."""
    parts = [instruction(spec), ""]
    if demos:
        fb = FEEDBACK[feedback]
        parts.append("Earlier mistakes on similar sentences, with the correct labels:")
        parts.append("")
        for d in demos:
            parts += [f"Example: {d.text}", f"Prediction: {d.prediction}", f"Correct Label: {d.label}",
                      fb["wrong"] if not d.correct else fb["correct"], ""]
    if initial is not None:
        parts.append(f"A first reading of the sentence below predicted: {initial}. "
                     "Do not assume this prediction is correct.")
    parts.append("Re-evaluate the sentence using the text as the only evidence.")
    if routes:
        parts.append("Pay particular attention to:")
        parts += [f"- {ROUTE_INSTRUCTIONS[r]}" for r in routes]
    else:
        parts.append(GENERIC_INSTRUCTION)
    parts += ["", f"Sentence: {text}", "Correct Label:"]
    return "\n".join(parts)


def format_verbalized(spec: TaskSpec, text: str) -> str:
    """Optional: verbalised confidence (ablation only; probabilities are the main signal)."""
    return (
        f"{spec.instruction} Possible labels: {', '.join(spec.labels)}.\n"
        'Return JSON only: {"label": <one label>, "confidence": <number between 0 and 1>}.\n\n'
        f"Sentence: {text}"
    )
