# Confidence-Aware Adaptive Feedback for LLM-Based Sentiment Analysis

**Teaching an LLM *when* and *how* to reconsider its own sentiment prediction.**

B.Tech project, Department of Information Technology, IIIT Allahabad  
**Team:** Satyam Naman (IIT2023250) · Aaryan Kuntal (IIT2023014) · Nitin Kumar (IIT2023264)  
**Supervisor:** Dr. Ramesh K. Bhukya

📄 [Project report (PDF)](docs/report.pdf) · 📊 [Presentation (PPTX)](docs/presentation.pptx)

---

## The idea in one paragraph

LLMs classify sentiment well from a few examples, but they stumble on **negation** ("not bad"), **contrast** ("great camera, but terrible battery"), **mixed opinions**, **sarcasm** ("Great! Another update that ruined the app") and **context** ("only 4 hours, which is impressive for this device"). The base paper, *Feedback-ICL* ([Xu et al., 2024](https://arxiv.org/abs/2406.02911)), improves accuracy by showing the LLM its own past right and wrong predictions inside the prompt. However, it treats every review the same way and uses one generic feedback sentence for every error.

This project adds a decision layer on top of it:

1. **Confidence gate.** After one Feedback-ICL call, read the LLM's probability for each label, calibrate it with temperature scaling, and **accept confident answers immediately (1 LLM call)**.
2. **Error-pattern detection.** For uncertain reviews only, detect *why* the review is hard (negation, contrast, mixed, sarcasm, context, intensifier).
3. **Targeted refinement.** Send **one** extra prompt with an instruction for that pattern, plus earlier mistakes showing the same pattern (**2 LLM calls**). A revert rule keeps the first answer if the second is less confident.

Result: extra cost is spent only where the model is unsure, and the feedback targets the likely mistake.

## Architecture

![Architecture](docs/images/architecture.png)

## Demo

A Gradio app shows every routing decision. **Left:** a confident review is accepted with 1 LLM call. **Right:** a sarcastic review falls below the threshold τ and gets a targeted second call.

| Confident → 1 call | Uncertain → 2 calls |
|---|---|
| ![Accepted with one call](docs/images/demo_accept.png) | ![Refined with two calls](docs/images/demo_refine.png) |

The exact prompts sent to the LLM are visible in the app:

![Prompts](docs/images/demo_prompts.png)

> The screenshots use the offline **mock model**, so they show the routing logic, not real model accuracy.

## What is new compared with the base paper

| Aspect | Base paper (Xu et al., 2024) | This project |
|---|---|---|
| When feedback is used | Same treatment for every input | Only when calibrated confidence < τ |
| Feedback content | One fixed sentence for all errors | Pattern-specific instruction per error type |
| Use of past mistakes | Wrong-pool examples as stage-1 demos | Also wrong-pool demos **with the same pattern** in refinement |
| Confidence | Not used | Label probabilities + temperature scaling |
| Threshold | n/a | Tuned on validation under a call budget |
| Safety of a second pass | No second pass | Revert rule, 2-call cap, blind-refinement ablation |
| Evaluation | Accuracy and F1 | + LLM calls, tokens, latency, cost, bootstrap CIs, McNemar tests |
| Controls | Retriever baselines | Random router at an equal trigger rate, ablations |

## Experimental conditions

| ID | Name | What it does | Calls / review |
|---|---|---|---|
| C0 | Plain ICL | 4 labelled examples, then the review | 1 |
| C1 | Feedback-ICL | The base paper | 1 |
| C2 | Always refine | C1 + a generic second call on **every** review | 2 |
| C3 | Confidence only | C1 + a generic second call if confidence < τ | ~1.3 |
| **C4** | **Proposed** | C1 + **targeted** second call with matched past mistakes if confidence < τ | ~1.3 |
| C5 | Random router | Same as C4 but refines **random** reviews at C4's rate (a control) | ~1.3 |

Ablations of C4: no past-mistake demos (`A_nodemos`), first answer hidden (`A_blind`), no revert rule (`A_norevert`).

## Verification results

The full pipeline was verified end to end on a **synthetic dataset with an offline mock model** (300 test reviews, seed 0):

| Condition | Macro-F1 (%) | Calls / review | Refined | Fixed / broken |
|---|---|---|---|---|
| C0 Plain ICL | 76.6 | 1.00 | 0% | – |
| C1 Feedback-ICL (base paper) | 81.7 | 1.00 | 0% | – |
| C2 Always refine | 87.1 | 2.00 | 100% | 23 / 7 |
| C3 Confidence only | 85.0 | 1.29 | 29% | 10 / 1 |
| **C4 Proposed** | **91.9** | **1.33** | **33%** | **28 / 0** |
| C5 Random router | 84.9 | 1.33 | 33% | 9 / 0 |

![F1 per condition](docs/images/results_f1.png)

> ⚠️ These numbers validate the **software**, not the method: the mock model is a lexicon program, not an LLM. Results on real data (SST-2, IMDb, Amazon, TweetEval, Poem) with Llama-3.1-8B are produced by the same pipeline (see [Running real experiments](#running-real-experiments)).

---

## Quick start (no GPU needed)

Requires **Python 3.10+**.

**Windows (PowerShell)**
```powershell
git clone https://github.com/mrm2025011LK/adaptive-feedback-sa.git
cd adaptive-feedback-sa
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
$env:PYTHONUTF8 = "1"
pip install -e ".[dev,demo]"
```

**macOS / Linux**
```bash
git clone https://github.com/mrm2025011LK/adaptive-feedback-sa.git
cd adaptive-feedback-sa
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,demo]"
```

**Then (any OS)**
```bash
pytest -q                                                          # 27 tests, ~10 s
afsa all --exp configs/exp_smoke.yaml --datasets toy --seeds 0    # full pipeline, mock model
afsa report --exp configs/exp_smoke.yaml                          # summary table
python demo/app.py --exp configs/exp_smoke.yaml --dataset toy --seed 0   # open http://127.0.0.1:7860
```

## Running real experiments

Real runs need a GPU (a free Colab T4 is enough for a 4-bit 8B model).

1. Install the LLM extras: `pip install -e ".[hf,dev,demo]"`.
2. Accept the licence for `meta-llama/Llama-3.1-8B-Instruct` on Hugging Face and run `huggingface-cli login`. Alternatively, set `model_name: Qwen/Qwen2.5-7B-Instruct` in `configs/exp_main.yaml`; it has no licence step.
3. Run:
```bash
afsa all --exp configs/exp_pilot.yaml --datasets poem                  # quick pilot: is C1 > C0?
afsa all --exp configs/exp_main.yaml  --datasets sst2 imdb amazon tweet_emotion poem --seeds 0 1 2
afsa report --exp configs/exp_main.yaml                                # runs/<exp>/report/summary.md
```

On Colab, open [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb). It keeps `runs/` and `cache/` on Google Drive, so a disconnect loses nothing: every stage is resumable and every LLM call is cached.

## Pipeline

![Pipeline](docs/images/pipeline.png)

| Command | What it does | Output (`runs/<exp>/<dataset>/seed<k>/`) |
|---|---|---|
| `afsa splits` | Frozen, leak-free pool / validation / test splits | `data/splits/...` + SHA-256 manifest |
| `afsa pool` | LLM's prior predictions on the 300-example pool → Pc / Pw | `pool_preds.jsonl` |
| `afsa stage1` | Plain ICL and Feedback-ICL on validation and test | `stage1_*.jsonl` |
| `afsa patterns` | Which error patterns really cause mistakes (validation) | `pattern_stats.json` |
| `afsa refine` | Second-call results for every review, cached | `refine_*.jsonl` |
| `afsa tune` | Temperature T and threshold τ (**validation only**) | `tune.json` |
| `afsa evaluate` | Conditions on test, significance tests, figures | `records/`, `metrics.json`, `figures/` |
| `afsa all` | All of the above, in order | |
| `afsa report` | Summary across datasets and seeds | `runs/<exp>/report/summary.md` |
| `afsa classify --text "..."` | Route a single review and print the trace | |
| `afsa detector-sample` / `detector-eval` | Score the pattern detector against hand tags | |

Add `--force` to recompute a stage; otherwise finished stages are skipped.

## Datasets

Downloaded automatically from Hugging Face on first use (IDs in [`configs/datasets.yaml`](configs/datasets.yaml)):

| Dataset | Domain | Labels |
|---|---|---|
| SST-2 | Movie sentences | negative, positive |
| IMDb | Long movie reviews (truncated to 256 words) | negative, positive |
| Amazon Reviews (en) | Product reviews; stars 1–2 / 3 / 4–5 | negative, neutral, positive |
| TweetEval Emotion | Tweets | anger, joy, optimism, sadness |
| Poem Sentiment | Poetry verses | negative, positive, neutral, mixed |

Per dataset and seed: **300** label-balanced pool examples (for prompts) and **600** validation examples (for tuning), both from the training split, plus a **fixed** test set of up to **2,000** reviews. Everything is repeated over **3 seeds**.

## How the key parts work

- **Confidence.** Prompts end with `Correct Label:`. The LLM's next-token probabilities are read only for the label words, giving a distribution over labels without generating any text. Confidence = the highest probability after **temperature scaling**: one T fitted on validation by minimising negative log-likelihood. → [`confidence/core.py`](src/afsa/confidence/core.py)
- **Threshold τ.** Swept on validation; the value with the best F1 under a call budget (default 1.30 calls per review) is chosen. → [`pipeline.py`](src/afsa/pipeline.py) `Run.tuned()`
- **Pattern detector.** Keyword and rule matching, with no model involved (e.g. a negation word within 3 words before an opinion word; praise next to a bad outcome for sarcasm). Optional spaCy dependency parsing for negation. → [`patterns/rules.py`](src/afsa/patterns/rules.py), [`patterns/lexicon.py`](src/afsa/patterns/lexicon.py)
- **Prompts.** Every template lives in one file. → [`prompts/templates.py`](src/afsa/prompts/templates.py)

## Project structure

```
adaptive-feedback-sa/
├── configs/            datasets.yaml, exp_main.yaml, exp_pilot.yaml, exp_api.yaml, exp_smoke.yaml
├── src/afsa/
│   ├── data/           dataset loaders, synthetic toy data, leak-free splits
│   ├── llm/            Hugging Face local backend, OpenAI-compatible API, mock model, SQLite cache
│   ├── prompts/        ICL, Feedback-ICL and refinement templates
│   ├── retrieval/      Random, BM25, SBERT, MMR, K-Means demo retrievers
│   ├── feedback_icl/   base paper: pool predictions, Pc/Pw, prompt builders
│   ├── confidence/     confidence signals, temperature scaling
│   ├── patterns/       error-pattern detector, pattern lift
│   ├── controller/     refinement, routing policies, online controller
│   ├── eval/           metrics, significance tests, plots, report
│   ├── pipeline.py     all experiment stages (resumable)
│   └── cli.py          the `afsa` command
├── demo/app.py         Gradio demo
├── notebooks/          Colab runner
├── tests/              27 automated tests
└── docs/               report, presentation, images
```

## Tech stack

Python · PyTorch · Hugging Face Transformers (4-bit Llama-3.1-8B-Instruct or Qwen2.5-7B-Instruct) · Hugging Face Datasets · scikit-learn · SciPy · rank-bm25 · sentence-transformers · SQLite · matplotlib · Gradio · pytest

## Notes

- `configs/exp_main.yaml` also defines an oracle router (`C6`) and a learned-router ablation (`A_learned`) for internal analysis; they are not part of the reported results. Delete those lines to skip them.
- The MMR retriever uses sentence-embedding similarity, whereas the base paper uses BERTScore.
- The Amazon star-to-label mapping and IMDb truncation are design choices and are documented in the report.

## References

1. H. Xu *et al.*, "Improving in-context learning with prediction feedback for sentiment analysis," 2024, [arXiv:2406.02911](https://arxiv.org/abs/2406.02911).
2. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017, pp. 1321–1330.
3. E. Riloff *et al.*, "Sarcasm as contrast between a positive sentiment and negative situation," in *Proc. EMNLP*, 2013, pp. 704–714.
4. L. Chen, M. Zaharia, and J. Zou, "FrugalGPT: How to use large language models while reducing cost and improving performance," 2023, arXiv:2305.05176.

The full list of 62 references is in the [report](docs/report.pdf).
