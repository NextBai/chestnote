# cxr-grounded-report — Gate-Before-Generate: 769 parameters decide *whether* something is abnormal before MedGemma draws a box

![CI](https://github.com/NextBai/cxr-grounded-report/actions/workflows/ci.yml/badge.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Model](https://img.shields.io/badge/🤗-model-yellow)](https://huggingface.co/LawrenceBai/cxrxvlm-gate)

> **Research use only・Not a medical device・Not for clinical diagnosis.**
> This repository ships no medical images, no annotation files and no model weights — only code, tests and
> technical documentation.

## 1. Positioning

A "decide-existence-first" grounded chest X-ray reporting system: the gate owns the existence decision, and
the language model only describes what the gate was allowed to speak about. Public output of an
electrical-engineering / computer-science coursework and thesis-research project.

## 2. Abstract

The most common failure of chest X-ray report generation is not an inaccurate box but a box that should not
exist at all. We lift that **existence decision** out of the language model and give it to a gate with
**769** trainable parameters (frozen `microsoft/rad-dino` + a single linear probe): normal images are
structurally short-circuited, which makes a false-positive box physically impossible, and only gate-passing
images reach `google/medgemma-4b-it` + the CURE adapter, which emit the report and its `[cx,cy,w,h]` boxes.
On 500 balanced images (250 normal + 250 abnormal, `seed=42`) drawn from the cleaned VinDr-CXR pool, the
**structural score is 78.0%** (Wilson 95% CI 74.2–81.4%), with **92.4%** normal suppression and **63.6%**
abnormal hit rate — but the gain over the gate-only baseline is only **+1.8pp**, McNemar **p = 0.289**,
**not statistically significant**. That unfavourable fact is one of the main contents of this showcase.

## 3. Key Results

- **Quantified what the gate buys and what it costs**: a per-image decomposition of the same 500 images
  (source: `results/e2e_50_cure_only_500/20260728_161934/per_image.jsonl`, retained by the author) shows CURE
  lifting NORM from 79.2% to **92.4%** (+13.2pp) while dropping ABN from 73.2% to **63.6%** (−9.6pp) — a net
  gain of +1.8pp.
- **Published the worse-looking but more defensible number**: same code, same seed — n=50 measured 88.0%,
  n=500 converged to 78.0% (`docs/results.md`, section 4). We keep 78.0% as the headline and retain the
  50-image figure as a sampling-variance lesson.
- **Documented four failed stages with root causes and decisions**: CURE LoRA SFT degraded the more it
  trained (mean-loss length bias → mode collapse; labels collapsing into the single word `finding`), the
  MedGemma-1.5 gate driving NORM precision toward 0%, the 86.7% hybrid scoring below contemporaneous pure
  CURE, and the R31 PG/sampling fallback demoted to opt-in because it broke greedy determinism
  (`docs/results.md`, section 6).
- **Did the uncertainty maths instead of hand-waving**: Wilson 95% CIs, exact-binomial McNemar, Wald 95% CI
  of the score difference and a reliability tier based on discordant-pair counts
  (`scripts/r34_final_mcnemar.py`); the 78.0% vs 74.2% gap against Lingshu-7B is **p = 0.104, not significant**.
- **Delivered runnable inference and a demo**: deployment package `inference/infer/` (CLI + Flask/SSE web
  demo, Traditional-Chinese UI) and **132 passing tests** (19 core + 113 inference, see section 7).

## 4. Architecture

```mermaid
flowchart LR
    A["input X-ray / 原始影像"] --> B["load + preprocess<br/>load_image_unicode_safe<br/>CLAHE clip=2.0 -> 448x448"]
    B --> C["Stage 1 gate<br/>Rad-DINO ViT-B/14 frozen<br/>masked mean pooling 768-d<br/>Linear(768->1)+sigmoid"]
    C -->|"p < 0.0557"| D["short-circuit<br/>fixed normal report + 0 bbox"]
    C -->|"p >= 0.0557"| E["Stage 2 generate<br/>medgemma-4b-it (gated)<br/>+ CURE LoRA, 4-bit NF4<br/>greedy, max 512 tok"]
    E --> F["parse + NMS<br/>cxcywh -> xyxy, size filter<br/>same-label suppression, area proxy"]
    D --> G["output / InferenceResult<br/>report + bboxes + meta"]
    F --> G
    G --> H["annotated PNG + JSONL"]
```

The intended two-layer complementarity and the actual failure modes are written up in
[`docs/architecture.md`](docs/architecture.md). Superseded routes (three-level feature injection, end-to-end
token-bbox, the self-trained phase1–4 stack) stay in `docs/adr/`; their code was deleted from this tree.

## 5. Results

The headline metric is the **structural score** (it only asks whether boxes exist, never whether they are
accurate; no IoU, no mAP). Split: 250 normal + 250 abnormal drawn with `seed=42` from the cleaned
12,000-image VinDr-CXR training pool — **that pool overlaps the gate's training data, so gate numbers are
in-sample**. Scripts, artifact filenames and credibility labels for every cell:
[`docs/results.md`](docs/results.md).

| Metric | Value | Wilson 95% CI | n / split | Producing script (in-repo) |
|---|---|---|---|---|
| NORM `n_bbox == 0` | **92.4%** | [88.4%, 95.1%] | 250 normal / VinDr | `scripts/verify_e2e_50.py` |
| ABN `n_bbox >= 1` | **63.6%** | [57.5%, 69.3%] | 250 abnormal / VinDr | `scripts/verify_e2e_50.py` |
| **Structural score** | **78.0%** | [74.2%, 81.4%] | 500 / balanced draw | `scripts/verify_e2e_50.py` |
| Gate-only (no generation layer) | 76.2% | [70.6%, 81.1%] | 500 / same images | `scripts/verify_e2e_gate_only.py` |
| Lingshu-7B `D_fewshot` (baseline) | 74.2% | [68.4%, 79.2%] | 500 / ids aligned 1:1 | `scripts/verify_e2e_lingshu7b_dfewshot_seed42.py` |
| Gate val AUC / threshold | 0.98262 / 0.05570 | — | validation 20% / VinDr (not an independent test split) | `docs/evidence/threshold.json.DEPRECATED` |
| Calibration recall_abnormal / recall_normal | 0.99573 / 0.60306 | — | validation 20% / VinDr (as above) | same file |
| Mean / median latency | 4,917 ms / 34 ms per image | — | 500 (265 short-circuited) | `scripts/verify_e2e_50.py` |
| Quality flag triggered | 57/500 = 11.4% | — | 500 | `inference/infer/cxrxvlm/inference/pipeline.py` F-17 |

**Paired tests (same 500 images, one consistent output-level criterion)**: CURE vs Lingshu-7B
p = **0.104** (not significant); CURE vs gate-only p = **0.289** (not significant). Per subgroup, Lingshu is
significantly better on NORM (p = 0.0004) while our system is significantly better on ABN (p = 0.0007) —
**opposite directions that cancel out**. This repo claims **no SOTA** and no win over any public model.

## 6. Quick Start

```bash
# 1) Install dependencies (the core test suite only needs pytest)
python -m pip install -r requirements.txt        # full training / inference stack
python -m pip install pytest                     # or just run the core tests

# 2) Get weights (gate checkpoint lives on Hugging Face; MedGemma is gated - accept the terms yourself)
pip install -U "huggingface_hub"
hf auth login                                    # accept the google/medgemma-4b-it terms in a browser first
hf download LawrenceBai/cxrxvlm-gate gate_model.pt --local-dir inference/infer/models

# 3) Run inference or the tests
cd inference/infer && python -m run --image path/to/xray.jpg --output results/   # deployment CLI
pytest                                            # 18 core tests (repo root)
cd inference/infer && pytest                      # 113 inference tests (needs CPU torch)
```

Web demo: `cd inference/infer && pip install -r demo/requirements.txt && python -m demo.app`.
Full environment, training, evaluation and the known script defects: [`docs/reproduction.md`](docs/reproduction.md).

## 7. Testing and CI

| Suite | Command | Result | Coverage |
|---|---|---|---|
| Core (torch-free) | `pytest` (repo root) | **19 passed** | bbox parsing, NMS, CURE GRG collate, smoke tests, publication gate (no agent files), GitHub/Hugging Face link allowlist |
| Inference (CPU torch) | `cd inference/infer && pytest` | **113 passed** | config, preprocess, pipeline, postprocess, result, visualize, utils, smoke |
| Syntax check | `python -m compileall -q .` | exit 0 | every `.py` file |
| Traditional-Chinese glyph gate | `python tools/zh_variant_scan.py` | `[OK] 未發現簡體字形` | every text file in the tree (`.md`, `.py`, `.mmd`, `.yml`, plus extensionless `.gitignore` / `LICENSE`), compared codepoint by codepoint |

GitHub Actions (`.github/workflows/ci.yml`) runs two jobs, `core` and `inference`, because the repository
contains two **same-named packages**, `src/cxrxvlm/` and `inference/infer/cxrxvlm/`: collecting both suites in
one pytest process binds the name to a single directory and aborts with
`ModuleNotFoundError: No module named 'cxrxvlm.inference.config'`. The glyph gate runs in `core` right after
the test suite: it is plain-text only, needs no torch, and reports the exact line and codepoint when it fails.
CI **skips** everything that needs a GPU,
gated weights or a dataset; the numbers above were measured on Python 3.12.10 in this public tree, which
contains no data and no weights.

## 8. Data Licensing

**No medical images, annotation files or weights are published with this repository.** Training and evaluation
use VinDr-CXR only (research use, downloaded by you); the PadChest-GR and MIMIC-CXR loaders ship in-tree but
were not used to train anything reported here; `google/medgemma-4b-it`,
`pamessina/medgemma-4b-it-cure` and `lingshu-medical-mllm/Lingshu-7B` each require you to accept their terms
with your own Hugging Face account. Details and acquisition steps:
[`docs/dataset-sources.md`](docs/dataset-sources.md).

## 9. Limitations & Disclaimer

- **Not clinical**: research use only, not a medical device, must not be used for diagnosis or any clinical
  decision. The fixed normal-path string already carries `[AI-generated, requires physician review.]`, and
  `meta["hallucination_risk"]` is a **mandatory human review** trigger, not a risk estimate.
- **Metric reach**: the structural score does not evaluate box localisation; this repo has **no** IoU, mAP or
  radiologist review. 92.4% does not mean "correctly judged normal" and 63.6% does not mean "lesion found".
- **Data bias and reproducibility bound**: all evaluation comes from a single dataset (VinDr-CXR) that overlaps
  the gate's training pool, so it is not an independent test split; most end-to-end numbers are
  **author-recorded, not independently re-reviewed**, the `results/` artifacts are not shipped, and bit-exact
  reproduction requires the same checkpoint, transformers version and seed.
- **We measured our own ceiling**: the gate-miss population sits far below the threshold (40 of 67 misses have
  `p_abnormal` rounding to 0.0), so 78% is a **structural ceiling**, not a tuning problem, and lowering the
  threshold would destroy the 92.4% normal suppression.

## 10. Citation & License

```bibtex
@misc{cxr_ground_report_2026,
  title  = {Gate-Before-Generate: A 769-Parameter Existence Gate for Grounded Chest X-Ray Report Generation},
  author = {Bai, Lawrence and others},
  year   = {2026},
  note   = {Course project / thesis research artefacts, preprint status: not peer reviewed.
            Research use only; not a medical device.},
  url    = {https://github.com/NextBai/cxr-grounded-report}
}
```

**Author role**: this repository is maintained solely by `NextBai` (academic site
<https://nextbai.github.io>), covering the data pipeline, gate training and calibration, the inference
deployment package, evaluation scripts and documentation. Earlier stages (the phase1–4 LLaMA grounding route)
and part of the data preparation involved coursework collaborators; their contributions are preserved as
decision records in `docs/adr/` rather than per-file attribution, and no third-party work is presented here as
my own independent result. Contact and bug reports go through **GitHub Issues** (no email is listed).

**License**: code and documentation are [MIT](LICENSE). This licence **does not cover** any third-party model
weights or medical datasets, whose terms are listed in [`docs/dataset-sources.md`](docs/dataset-sources.md),
and it **constitutes no warranty** of medical, clinical or commercial fitness.
