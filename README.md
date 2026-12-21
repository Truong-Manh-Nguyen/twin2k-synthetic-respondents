# More customers or more of the same?

**Do LLM synthetic respondents improve small-sample purchase-intent estimates more than plain statistical shrinkage?**

This repository contains the code, aggregate results and paper for a held-out test of LLM "synthetic respondents" on the Twin-2K-500 panel. In this setting, they did not beat equally tuned statistical shrinkage.

## Why this question

A firm testing a new product often has only a handful of survey answers. With five respondents the standard error of a purchase rate near 50% is about 22 points. A language model appears to offer a cheap way to collect more answers. A firm could generate a hundred artificial customers, ask them the same question and pool their answers with those of real customers.

Most published evidence compares these pooled estimates with the raw sample mean. This is an easy benchmark to beat because any estimator that pulls a tiny sample toward a plausible middle value lowers error, even when that value carries no information. For a fair comparison, a statistical estimator without LLM input should use the same data, tuning procedure and decision rule.

## Research question and hypotheses

> Given the same n real respondents, does adding LLM synthetic respondents reduce the error of a product's estimated purchase rate more than equally tuned shrinkage toward 0.5?

| | Arm | Reference |
|---|---|---|
| **H1** (primary) | Shrink the sample mean toward the LLM's synthetic purchase rate | Shrink toward 0.5 |
| **H2a** | Same, after subtracting the LLM's average bias on development products | Shrink toward 0.5 |
| **H2b** | Sample mean plus a bias correction inspired by prediction-powered inference | Shrink toward 0.5 |
| **H3** | Shrink toward an XGBoost prediction from demographics and regular price (no LLM) | Shrink toward the development-product mean |

The study used wave-4 purchase questions from Twin-2K-500, with 10 development products and 10 held-out test products. Each sample size (n = 3, 5, 10, 20, 50 real respondents) had 30 repetitions. Qwen3-8B generated 100 synthetic respondents per sample (open weights, pinned commit, run with vLLM). All weights were tuned on development products and frozen, with their SHA-256 recorded, before the single analysis of the test products.

## Result

- No LLM arm beat tuned shrinkage in any technically valid cell (n = 5, 10, 20). For H1 at n = 5, shrinkage toward 0.5 had lower squared error by 20.1 × 10⁻³ (95% interval 16.4 to 24.3). The LLM cells at n = 3 and 50 failed pre-set validity limits and are not counted.
- H1 and H2a improved on the raw sample mean in the valid cells, and H2b did not. However, a constant of 0.5 at the H1 weight performed better than H1 at n = 5 and about as well at n = 10 and 20. Shrinkage accounted for most of the apparent improvement.
- In the valid cells, synthetic respondents said Yes 36 to 38 points more often than real respondents and ranked products only moderately well (rank correlation 0.50 to 0.65). Of the 83 to 86 valid synthetic profiles per sample in those cells, only 26 to 54 were distinct.
- The XGBoost prior, which used demographics and regular price, did not beat the simple development-product prior.
- An exploratory check of launch decisions gave no consistent winner. The LLM alone did best at a 40% threshold and far worse than shrinkage at 30% and 50% (paper, Section 6.7).

Full numbers: [`paper/`](paper/) and [`results/test_analysis/`](results/test_analysis/).

## What is in the repository

| Folder | Contents |
|---|---|
| `src/scr/` | Python package: data parsing and audit, split and outcome guard, profile and decision prompts, vLLM/transformers backends, estimators, evaluation, reports |
| `tools/` | Analysis scripts for the development and test stages, notebook builders |
| `tests/` | pytest suite on synthetic fixtures (software tests only, never evidence) |
| `configs/` | Experiment settings, prompt text, product table |
| `notebooks/` | Colab notebooks used for the CPU audit and the GPU runs |
| `docs/` | Design overview, data audit, literature matrix |
| `results/` | Aggregate test outputs (hypothesis tests, per-product errors, diagnostics), the LLM estimates of each sample (`test_main_llm_estimates.csv`) and development audit summaries; no person-level rows |
| `paper/` | Manuscript (English and Vietnamese), figures and the scripts that build them |

## Reproducing

```bash
pip install -e ".[test,report,ml]"
python tools/build_notebook.py
python tools/build_cpu_audit_notebook.py
python -m pytest -q                      # software tests on synthetic fixtures
```

`pilot_colab.ipynb` and `colab_cpu_audit.ipynb` keep the code version used for the development run (bundle SHA-256 `213fe801…`). The two build commands replace it with the current code, which one of the tests expects. `twin2k_test_L4.ipynb` was rebuilt after the test run with the same code logic. It no longer contains the protocol, so its step 7 needs the frozen file at `/content/PROTOCOL.md`.

The exploratory checks added after the test run, the figures and the Word files need no survey data:

```bash
python tools/posthoc_product_checks.py --per-product results/test_analysis/test_per_product.csv --out posthoc_check
python tools/posthoc_decision_accuracy.py --estimates results/test_analysis/test_main_llm_estimates.csv --out posthoc_check
cd paper && python figs.py && python build_docx.py paper_en.md paper_en_rebuilt.docx
```

Download the real data from Hugging Face (`LLM-Digital-Twin/Twin-2K-500`, revision f883165a) in an environment with access to the dataset, such as Colab. The commands for the audit, baselines and analysis are in [`docs/GPU_PILOT_RUNBOOK.md`](docs/GPU_PILOT_RUNBOOK.md) and the notebooks. The generation runs need one GPU (an NVIDIA L4 was used on Colab).

## Data policy

No participant-level data, model outputs at person level, split lock or checkpoints are stored here (see `.gitignore`). Only the code, aggregate results and paper are published.

## How the study was run

The study began with a written protocol, followed by a feasibility pilot and the main development run. The protocol and the weights were then frozen on the author's instruction, and the test products were analysed once. Every deviation from the original plan is listed in the paper (Appendix A).

The frozen protocol (v1.7) is not in this repository. The author keeps it and provides it on request. Its SHA-256 is `34056a14ebe3f09b5673c3334376786a7e672c38b2b63579e1461d4165e80d64`. Code comments and documents here cite its section numbers.

## Use of AI tools

The author determined the research question, design and interpretation, directed the work, approved each stage and takes full responsibility for the study and the paper. AI tools supported the work under the author's direction. Claude Code supported coding, testing, analysis, drafting and translation. ChatGPT and Gemini supported data checks, language editing and checks of the work. Qwen3-8B generated the synthetic profiles and purchase answers under study. The paper gives the details.

## Citation

Nguyen, T. M. (2026). *More customers or more of the same? A frozen, held-out test of LLM synthetic respondents for small-sample purchase-intent estimation* [Working paper].

## Licence

The code is released under the [MIT licence](LICENSE). This covers `src/`, `tools/`, `tests/`, `fixtures/`, `notebooks/`, `configs/` and the scripts in `paper/`.

The paper text and figures are © 2026 Truong Manh Nguyen, all rights reserved. The other documents and the result files (`README.md`, `docs/` and `results/`) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Product names, regular prices and the survey question wording come from the Twin-2K-500 dataset and its paper ([Toubia et al., 2025](https://doi.org/10.1287/mksc.2025.0262)). The dataset is licensed under CC BY 4.0. Qwen3-8B is licensed under Apache 2.0 and is not redistributed here.
