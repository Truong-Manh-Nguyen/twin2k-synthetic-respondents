# P0 Literature matrix

**Reading level.** FT = full text read. CODE = repository or instrument docs read directly. SNIP = web-search result snippet only; abstract and full text *not* read. NONE = not accessible.
**Access.** At first arXiv, SSRN and Hugging Face were blocked. After the user allowed arxiv.org, the container fetched arXiv:2505.17479v1, and only App. A.8 / Table A4 were read at full text. The web-fetch tool still cannot resolve these hosts. No SSRN item has been read. Everything marked SNIP must be re-read before citation. **No novelty claim is made.** Failing to find similar work is not evidence that none exists.

| # | Source | Level | Question | Data | Information each model may see | Baselines | Reported result (as seen) | Open gaps for us |
|---|---|---|---|---|---|---|---|---|
| 1 | Toubia, Gui, Peng, Merlau, Li, Chen (2025) *Twin-2K-500*, arXiv:2505.17479; Marketing Science 44(6):1446–1455 per snippet (doi 10.1287/mksc.2025.0262) | SNIP + CODE + FULL (App. A.8 / Table A4 only) | Dataset for building and benchmarking digital twins | N = 2,058 US participants, 4 waves, ~500 questions incl. pricing survey; W4 repeats tasks (test–retest) | Twins: full persona from W1–3 (rich) | Test–retest; ML (XGBoost in repo `ml_prediction/`) | Snippet: "high quality … promise for digital twins"; ~72% avg accuracy, 88% relative accuracy (from a later summary snippet) | Pricing design: App. A.8 read (0–200% in 20% steps, randomised order, Table A4 products and regular prices); rest of paper at snippet level; small-n augmentation not addressed |
| 2 | Authors' code, `tianyipeng-lab/Digital-Twin-Simulation` @f1eed51 | CODE | Pipeline: persona→text→LLM→eval incl. `pricing_analysis.py` | HF dataset | GPT-4.1-mini with full persona | test–retest | — | Price parser assumes token number = product, order = position; inconsistent with `_test` format (DATA_AUDIT §3) |
| 3 | Peng, Gui, Merlau, Toubia et al. (2025) mega-study / "Digital Twins as Funhouse Mirrors", arXiv:2509.19088 | SNIP | How well do twins replicate 19 pre-registered studies? | Twin-2K-500 sample + twins, 164 outcomes | Full 500-question persona per twin | Human responses | Individual-level r ≈ 0.20 (later version); distortions: stereotyping, insufficient individuation, representation and ideological bias, hyper-rationality; less variance than humans | **Negative/mixed**: twins with rich profiles still compress heterogeneity, so augmentation from n people may lose diversity. Our diagnostics test this |
| 4 | Angelopoulos, Bates, Fannjiang, Jordan, Zrnic (2023) Prediction-powered inference, *Science* 382:669–674 | SNIP | Valid inference combining few labels with many ML predictions | Various | Predictions on labeled and unlabeled real units | Classical estimator | Valid CIs; tighter when predictions are accurate | PPI needs real unlabeled units; we have only *synthetic* units, so validity is an assumption (PROTOCOL §6) |
| 5 | Broska, Howes, van Loon (2025) Mixed subjects design, *Sociological Methods & Research* 54(3):1074–1109 | SNIP | Treat LLM predictions as informative observations alongside humans | Experiments | LLM predictions of humans | Human-only | Precision gains; a commentary snippet says effective-sample gains are only up to ~15% even with many LLM draws | Closest methodological prior: our `ppi_B0`/`combo` arms replicate this logic in a market-research small-n setting |
| 6 | Maier et al. (2025) "LLMs reproduce human purchase intent via semantic similarity elicitation", arXiv:2510.08338 | SNIP | Can LLMs reproduce purchase-intent Likert distributions? | 9,300 human responses (personal-care products) per snippet | Demographic personas + product concept | Direct numeric rating | Direct ratings poor; SSR mapping reaches ~90% of test–retest reliability (snippet) | Distribution-level, not small-n error vs sample mean; binary Yes/No here |
| 7 | Pew Research Center (30 Sep 2026) "Methodology: silicon samples" | SNIP | Can AI stand in for survey takers? | ATP panel, digital twins per member | Rich panel data | Human survey | "Not really"; ~12 pp average difference (snippet) | **Negative**; opinion items, not purchase |
| 8 | "Silicon Samples Match the Answers but Not the Respondents", arXiv:2610.30900 | SNIP | Respondent-level coverage of silicon samples | 6 LLMs | Personas | — | Coverage gap at respondent level | Negative on diversity: motivates copy/diversity checks |
| 9 | "Answering the persona, not the person", arXiv:2611.27449 | SNIP | Over-determination in synthetic respondents | Cites the 19-study megastudy | Personas | — | Individual r ≈ 0.2; lower variance | Negative |
| 10 | "When Synthetic Users Fail" (2026), alphaxiv 2607.26348 | SNIP | Cross-domain benchmark of LLM-simulated survey responses | Multi-domain | Personas | — | Failures not fixed by larger models (snippet) | Negative |
| 11 | Analytic-flexibility paper on silicon samples, arXiv:2509.13397 | SNIP | Sensitivity of human–silicon correspondence to analyst choices | — | — | — | A few decisions change correspondence a lot | Supports pre-registration and locked prompts |
| 12 | "The Silicon Sample", SSRN 5835122 (named in brief) | NONE | — | — | — | — | Could not access; search did not confirm title or authors | **Unverified: do not cite until read** |
| 13 | "Where Synthetic Respondents Fail", SSRN 6835019 (named in brief) | NONE | — | — | — | — | Could not access; no matching SSRN page found by search | **Unverified: do not cite until read** |
| 14 | Hugging Face dataset card, Twin-2K-500 | NONE (blocked) | — | — | — | — | Licence cc-by-4.0 per snippet only | Notebook records licence and gating from the Hub API |

Background methods named without a session check (citation details to verify before use): empirical-Bayes /
beta-binomial shrinkage (Efron & Morris 1975); Argyle et al. (2023) "Out of One, Many"; Brand, Israeli & Ngwe
"Using LLMs for market research" (search returned nothing in this session).

## Positioning (proposal, not a novelty claim)
Closest prior work: (5) mixed subjects design and (4) PPI, which combine humans with LLM predictions, and (1, 3) Twin-2K-500 twins built from rich profiles.
A **replication-and-extension** framing seems apt. Verifiable differences:
1. At inference, the LLM sees only the *n* sampled people (demographics), never other real profiles.
2. Error curves over n = 3…50 for a binary purchase task with randomised prices, reported per product.
3. Paired squared-error differences versus the sample mean and pre-specified shrinkage, with technical controls (bootstrap, parametric generator) showing what "more rows" alone does.
4. A price-marginal estimand, kept separate from price-specific claims.

Each of these must be re-checked against items 1, 3, 5, 12 and 13 at full-text level before any claim is made.

**Reading-level note.** FULL = full text read in this session; SNIP = search-engine snippet or summary only.
arXiv:2505.17479v1 (Twin-2K-500 paper) was fetched by container curl after arxiv.org was allowed. **Appendix A.8 and
Table A4 were read at full text** and used for product identity and grids. The other sections of that paper and all
other rows remain at the level stated in the table. No SSRN item has been read.
