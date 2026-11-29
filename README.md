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

> ⚠️ These numbers validate the **software**, not the method: the mock model is a lexicon program, not an LLM. Results on real data (SST-2, IMDb, Amazon, TweetEval, Poem) with Llama-3.1-8B are produced by the same pipeline (see [Train and test with a real LLM](#4-train-and-test-with-a-real-llm)).

---

## Running locally

There is no model training in the usual sense: the LLM's weights are never changed. "Training" here means building the prompt pool and fitting the temperature **T** and threshold **τ** on the validation split. "Testing" means scoring every condition on the held-out test split. You also get a unit-test suite for the code itself.

| You want to… | Hardware | Config |
|---|---|---|
| Check the whole pipeline and UI work | Any laptop (CPU) | `configs/exp_smoke.yaml` (offline mock model, toy data) |
| Real results with a local LLM | NVIDIA GPU (≥ 8 GB VRAM for 4-bit 8B) | `configs/exp_pilot.yaml`, `configs/exp_main.yaml` |
| Real model on a Mac | Apple Silicon, ≥ 32 GB unified memory | your own `configs/exp_mac.yaml` ([see below](#macos-apple-silicon-without-4-bit)) |
| Real results without a GPU | Internet + API key | `configs/exp_api.yaml` |

### 1. Install

Requires **Python 3.10 or newer** and `git`.

**macOS / Linux (Terminal)**
```bash
git clone https://github.com/mrm2025011LK/adaptive-feedback-sa.git
cd adaptive-feedback-sa
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,demo]"             # mock model + tests + web UI
# pip install -e ".[hf,dev,demo]"        # add this for real Hugging Face models
```

**Windows (PowerShell)**
```powershell
git clone https://github.com/mrm2025011LK/adaptive-feedback-sa.git
cd adaptive-feedback-sa
py -3 -m venv .venv
.venv\Scripts\Activate.ps1               # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
$env:PYTHONUTF8 = "1"                    # UTF-8 file I/O; set it in every new terminal
python -m pip install --upgrade pip
pip install -e ".[dev,demo]"
# For an NVIDIA GPU, install CUDA PyTorch first, then the HF extras:
# pip install torch --index-url https://download.pytorch.org/whl/cu121
# pip install -e ".[hf,dev,demo]"
```
In Command Prompt (`cmd.exe`), activate with `.venv\Scripts\activate.bat` and use `set PYTHONUTF8=1`.

Open a new terminal later? Activate the environment again (`source .venv/bin/activate` or `.venv\Scripts\Activate.ps1`) before running any command below. Run every command from the repository root.

### 2. Run the unit tests

```bash
pytest -q                 # 27 tests, about 10 s, no GPU or internet needed
```

### 3. Train and test offline (mock model, about 10 s on CPU)

These commands are the same on macOS, Linux and Windows:
```bash
afsa all    --exp configs/exp_smoke.yaml --datasets toy --seeds 0    # splits → pool → stage 1 → patterns → refine → tune → evaluate
afsa report --exp configs/exp_smoke.yaml                             # writes runs/smoke/report/summary.md
```

To run the stages one at a time (same order as `afsa all`):
```bash
afsa splits   --exp configs/exp_smoke.yaml --datasets toy --seeds 0
afsa pool     --exp configs/exp_smoke.yaml --datasets toy --seeds 0
afsa stage1   --exp configs/exp_smoke.yaml --datasets toy --seeds 0
afsa patterns --exp configs/exp_smoke.yaml --datasets toy --seeds 0
afsa refine   --exp configs/exp_smoke.yaml --datasets toy --seeds 0
afsa tune     --exp configs/exp_smoke.yaml --datasets toy --seeds 0   # "training": fits T and τ on validation
afsa evaluate --exp configs/exp_smoke.yaml --datasets toy --seeds 0   # "testing": all conditions on the test split
```
Finished stages are skipped. Add `--force` to recompute one.

### 4. Train and test with a real LLM

**NVIDIA GPU (Linux or Windows), or Colab.** Install the `hf` extras (step 1). Then accept the licence for `meta-llama/Llama-3.1-8B-Instruct` on Hugging Face and log in. If you would rather skip the licence step, set `model_name: Qwen/Qwen2.5-7B-Instruct` in `configs/exp_main.yaml`.
```bash
hf auth login                       # older huggingface_hub: huggingface-cli login
afsa all --exp configs/exp_pilot.yaml --datasets poem                                              # quick pilot: is C1 > C0?
afsa all --exp configs/exp_main.yaml  --datasets sst2 imdb amazon tweet_emotion poem --seeds 0 1 2   # full study
afsa report --exp configs/exp_main.yaml                                                            # runs/main_llama31_8b/report/summary.md
```

On Colab, open [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb). It keeps `runs/` and `cache/` on Google Drive, so a disconnect loses nothing: every stage is resumable and every LLM call is cached.

#### macOS (Apple Silicon) without 4-bit

4-bit loading (`bitsandbytes`) needs an NVIDIA GPU, so on a Mac the model has to load in float16 on the Apple GPU (MPS). Create `configs/exp_mac.yaml`:
```yaml
base: exp_main.yaml
name: mac_qwen25_7b
model:
  model_name: Qwen/Qwen2.5-7B-Instruct
  load_in_4bit: false
  batch_size: 2
data:
  test_size: 300
seeds: [0]
```
Then run:
```bash
pip install -e ".[hf,dev,demo]"      # if bitsandbytes fails to install: pip install torch transformers accelerate datasets sentence-transformers
afsa all --exp configs/exp_mac.yaml --datasets sst2
afsa report --exp configs/exp_mac.yaml
```
A 7–8B model needs about 16 GB in float16, so use a Mac with at least 32 GB of memory. On a smaller Mac, try a smaller model such as `Qwen/Qwen2.5-1.5B-Instruct`. These runs are slow, so they suit checks rather than the full study.

**Through an API (no GPU, any OS).** Edit `configs/exp_api.yaml`: set the model, which must return logprobs, its prices, and `base_url` if you use a self-hosted vLLM server. Then:
```bash
pip install -e ".[hf,api,dev,demo]"
export OPENAI_API_KEY=sk-...            # Windows PowerShell: $env:OPENAI_API_KEY = "sk-..."
afsa all --exp configs/exp_api.yaml --datasets sst2 --seeds 0
afsa report --exp configs/exp_api.yaml
```

Outputs for every run go to `runs/<exp name>/<dataset>/seed<k>/`: metrics in `metrics.json`, figures in `figures/`. LLM responses are cached in `cache/*.sqlite`, so a re-run costs nothing.

### 5. Interactive web UI for classifying reviews by hand

The Gradio app loads the tuned τ and T from a **finished run**, so first run `afsa all` (or at least through `afsa tune`) for the same experiment, dataset and seed. Then:

```bash
# offline mock model (after step 3)
python demo/app.py --exp configs/exp_smoke.yaml --dataset toy --seed 0

# real model (after step 4), e.g. Amazon, seed 0
python demo/app.py --exp configs/exp_main.yaml --dataset amazon --seed 0
```
Open **http://127.0.0.1:7860** in your browser. Type or paste a review and press **Classify** (or Enter). The app shows the final label, the number of LLM calls (1 or 2), the confidence against τ, label probabilities before and after refinement, the patterns it detected, and the exact prompts it sent. Press `Ctrl+C` in the terminal to stop it.

| Option | Default | Meaning |
|---|---|---|
| `--exp` | `configs/exp_main.yaml` | Experiment config |
| `--dataset` | `amazon` | Dataset whose run and label set to use |
| `--seed` | `0` | Seed of the finished run |
| `--condition` | `C4` | Routing policy to demo (`C3`, `C4`, `A_blind`, …) |
| `--port` | `7860` | Port to serve on, e.g. `--port 8080` |
| `--share` | off | Also create a temporary public `gradio.live` link |

To classify a single review in the terminal without the UI (prints the full routing trace as JSON):
```bash
afsa classify --exp configs/exp_smoke.yaml --datasets toy --seeds 0 --text "Great! Another update that completely ruined the app."
```

### Troubleshooting

| Problem | Fix |
|---|---|
| `afsa: command not found` | Activate `.venv`, then run `pip install -e ".[dev,demo]"` again from the repo root |
| `Activate.ps1 cannot be loaded` (Windows) | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again |
| `UnicodeDecodeError` / encoding errors (Windows) | `$env:PYTHONUTF8 = "1"` in the same terminal |
| UI fails with `Couldn't start the app … startup-events failed (code 504)` | An HTTP proxy is intercepting localhost. macOS/Linux: `export NO_PROXY=localhost,127.0.0.1`. PowerShell: `$env:NO_PROXY = "localhost,127.0.0.1"` |
| `Port 7860 is in use` | Add `--port 7861` |
| UI or `classify` errors with a missing file | That run is unfinished: run `afsa all` with the same `--exp`/dataset/seed first |
| `bitsandbytes` / CUDA errors on a Mac | Use `load_in_4bit: false` ([macOS section](#macos-apple-silicon-without-4-bit)) |
| Hugging Face `401` / gated repo | Accept the model licence on its HF page, then `hf auth login` |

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
