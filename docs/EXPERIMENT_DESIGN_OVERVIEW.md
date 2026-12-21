# Experiment design overview (plan, not results) — 18 Dec 2026 (v1.4)

This summarises protocol v1.4 (not in this repository), which is authoritative and not yet frozen. It is a plan: no real-model run has happened yet, and no result exists. Numbers marked [EXT] come from a separate Colab CPU audit and were matched by this pipeline's own real-data CPU audit on 18 Dec 2026. Numbers marked [TBD] are still to be filled in.

## 1. Question (unchanged)
Take the same *n* real respondents. Does adding LLM-generated synthetic respondents reduce the error of a product's purchase-rate estimate, compared with the sample mean and simple statistical baselines? How does the gain change with *n* ∈ {3, 5, 10, 20, 50}?

## 2. Real respondents
* Twin-2K-500 at revision `f883165a…`: 2,058 persons. Target: wave-4 purchase intent ("Would you buy …?", Yes/No) on the 40 Table A4 products.
* Person-level roles come from a hash of (salt, pid) and are shared across all waves. [EXT] role sizes:

| Role | Persons | Use |
|---|---|---|
| dev_frame | 297 | real samples S for development (tuning λ and k) |
| dev_truth | 382 | "truth" θ̂ for development |
| test_frame | 501 | real samples S for the final test (locked) |
| test_truth | 878 | "truth" θ̂ for the final test (locked) |

* Products: 40 eligible [EXT]. Ten dev products ([EXT] A4 rows 3, 6, 11, 15, 16, 17, 20, 21, 26, 35) and ten test products are chosen by an outcome-blind seeded draw; the remaining 20 are reserve. Test products and test roles stay locked (`OutcomeGuard`) until the unlock record exists.
* A real sample S is *n* persons drawn from the complete-case frame: an answer on every product in the set plus a fully decoded profile [TBD frame size]. The same S is used by every method and every product (paired design).
* Truth θ̂_j is the share of "Yes" over all valid answers of verified persons in the disjoint truth role, for estimand E1 (purchase share under the observed randomised price distribution). E2, the price-specific rate, is disabled.

## 3. Synthetic respondents (LLM arms)
* Model: Qwen/Qwen3-8B, bf16, thinking off, T = 1.0, top-p = 0.95, top-k disabled. The model commit is pinned at run time.
* **Profile stage.** The model sees the *n* real profiles, which contain the 14 W1 demographics only: no answers, no prices, no persona text. It writes one new JSON profile per call, validated against the allowed values. K = 100 profiles per (n, rep) in the main design; K = 10 in the pilot. Invalid profiles and exact copies of a real profile are dropped and counted.
* **Decision stage.** There is one prompt per (synthetic profile, product), in the instrument's wording. The price is drawn from the item's 11-level Table A4 grid (assumption A1: uniform; an empirical dev-only sensitivity check is planned). The price seeds are common across arms. The answer must be YES or NO; first-token P(YES) is logged as a diagnostic.
* **Conditioning on the small real sample.** Every synthetic profile for (n, rep) is generated from that rep's sample S only. Each of the K calls sees the same prompt:
  * the n real profiles as "Respondent 1…n", each with the 14 decoded demographics;
  * the allowed values;
  * one fixed instruction.

  For n = 3 there are 3 profile lines; for n = 50 there are 50. There are no answers, prices or persona text, and nothing from other reps. Only the sampling seed differs between calls. Test: `tests/test_model_information.py`.
* **Price assumption A1 and E1.** A1 affects only the synthetic arms. Truth and real baselines use observed answers. The price part of the bias is ≤ TV(π, u) × the range of the model's price curve. Pre-specified sensitivity, with no new calls, reweights the same decisions to the dev token frequencies of both candidate fields (PROTOCOL §2 v1.3). λ is not re-tuned, and the result is never made primary.
* Branch B0 (primary): no prompt contains any purchase answer. B1, which shows "k of n said yes", is secondary and comes after B0.

## 4. Estimators compared (same S)
| Family | Method | Note |
|---|---|---|
| Baseline (primary) | `sample_mean` ȳ | the reference for Δ |
| Baselines | `shrink_fixed` (Σy+1)/(n+2); `shrink_k` tuned on dev (equal-tuning non-LLM arm); `shrink_devprior` (cross-product prior, reported separately) | |
| Technical controls | `param_gen`, `bootstrap` | should add no information |
| LLM | `ai_only` = mean of synthetic decisions | |
| LLM | `combo` = (Σy + λΣd)/(n + λK_valid), λ tuned per n on dev | main LLM arm |
| LLM (exploratory) | `synthcorr_B0` = mean(d_synth) + mean(y − f_real) | not PPI; reported unclipped, clipped, and with the clip rate |

## 5. Sample sizes and call counts (per model, branch B0)
| Run | ns | reps | K | products | profile calls | decision calls |
|---|---|---|---|---|---|---|
| Pilot (dev, feasibility only) | 5, 20 | 2 | 10 | 2 | 40 | 180 |
| Main dev (tuning) | 3, 5, 10, 20, 50 | 30 | 100 | 10 | 15,000 | 150,000 + 26,400 real-profile |
| Main test (after unlock) | same | 30 | 100 | 10 | 15,000 | 150,000 + 26,400 |
| Generation-variance sub-design | 5, 20 | 10 | 100 | 10 + 10 | 4,000 | ≈ 40,000 + 5,000 |

Counts are before retries. Profiles are reused across products within (n, rep, gen).

## 6. Metrics
* Per (method, n, rep, product): squared error SE = (est − θ̂)². Primary outcome: Δ = SE(sample_mean) − SE(method); positive means an improvement.
* Aggregation: mean over reps within a product, then an equal-weight mean over the 10 products.
* Also reported: MSE, MAE, signed bias, per-product tables, invalid and copy rates, fallback counts, GPU hours and tokens.
* Before any summary there is a schedule validation: no duplicates, no missing or extra rows, baseline pairs with the same truth and the same sample hash.

## 7. Statistical uncertainty
* Primary: a rep-block bootstrap of mean Δ, resampling whole reps so the same people stay together across products.
* Per product: the mean Δ with its SE across reps.
* Across products: product bootstrap and leave-one-product-out, descriptive only (there are just 10 products).
* Variance components: sampling versus generation, from the gens = 2 sub-design.
* Reps can share people, and AI profiles are not independent people. Neither is treated as independent evidence. Inference covers these products and this population.

## 8. What counts as evidence
Only real-data runs with a real model count, on dev for development and on test after unlock. Fixture and mock runs are software tests only; the pilot with K = 10 is feasibility and cost only, never tuning or claims.
