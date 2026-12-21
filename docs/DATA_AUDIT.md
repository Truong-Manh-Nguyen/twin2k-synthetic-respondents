# P1 Data audit — Twin-2K-500 (protocol v1.4; status updated 18 Dec 2026)

Status labels: **RAN-LOCAL** (executed in this cloud session), **EXTERNAL** (aggregate numbers observed by the
coordinator's separate Colab CPU schema audit and passed to us; *not* reproduced locally), **CODED**
(executable assertion exists, awaiting a run on the real files), **OPEN** (unresolved).

## 1. Access and provenance

| Item | Value | Status |
|---|---|---|
| Repository | `LLM-Digital-Twin/Twin-2K-500` (Hugging Face, dataset) | — |
| Revision to pin | `f883165a3026fde855dfd448e0cd16443ab257b6` | EXTERNAL (coordinator) |
| Local download | `question_catalog.json` downloaded at the pinned revision (sha256 `e72e305f…`) after the user allowed huggingface.co. Large CSV/parquet files redirect to the CDN host `us.aws.cdn.hf.co`, which is not allowed. That download hung and was stopped; a second environment request was aborted and the user asked for no further environment changes. Not bypassed. | RAN-LOCAL (`docs/NETWORK_LOG.md`) |
| Licence / terms | cc-by-4.0 according to a web-search snippet; dataset card not read directly | OPEN: notebook step 3b records `license`/`gated` from `dataset_info`. Closed 21 Dec 2026: the dataset card at revision f883165a says CC BY 4.0, not gated |
| Checksums | computed by `scr.data.fetch_minimal` → `data/raw/manifest.json` (sha256, bytes, repo path) | CODED |
| Authors' code | `github.com/tianyipeng-lab/Digital-Twin-Simulation` @ `f1eed510c9a4fb47aaa9bb46e178aaa2d9224623` (Apache-2.0) | RAN-LOCAL (cloned, read) |

Minimal files (resolved by listing the repo at the pinned revision; basename match, no guessing):
`question_catalog.json`, `wave1_3_response.csv`, `wave4_response.csv`, `raw_data/wave_4_numbers_anonymized.csv`;
optional `raw_data/wave_4_labels_anonymized.csv` (Yes/No label text for code inference), `raw_data/wave_3_numbers_anonymized.csv`.
No model weights and no `full_persona` are downloaded at this step.

## 2. External aggregate notes (coordinator, Colab CPU, revision f883165a…) → executable checks

Every number below is encoded in `scr.data.EXTERNAL_EXPECTED` and checked by `scr.data.check_external`
(notebook step 4; CLI `scr audit --expect-external --strict`). They have **not** been reproduced in this session.

| # | Observation | Check key(s) |
|---|---|---|
| E1 | `wave1_3_response.csv` shape (2058, 761); `wave4_response.csv` (2058, 127); same 2058 unique `pid` | `shapes.*`, `pid.*` |
| E2 | **Both** clean files contain the 40 fields `QID9_1 … QID9_40`. Raw wave 3 has 40 purchase items (repeated measure) | `qid9_present.*` |
| E3 | Catalogue is a list of dicts; W4 mapping e.g. `formatted_column=40_Q295`, `QuestionID=catalog_csv_column=QID9_40` | `catalog.type` |
| E4 | Raw W4 numbers (`dtype=str`, `skiprows=[1,2]`): `TWIN_ID` = `pid`; `i_Q295` = clean `QID9_i` in 82,320/82,320 cells (exact export string) | `raw_w4_vs_clean_w4.agree_text` |
| E5 | Raw W3 `i_choice` vs clean W1–3 `QID9_i`, ID-aligned, 82,320 cells, 0 missing. **Two distinct metrics:** numeric equivalence (`pd.to_numeric`; only where both cells are non-empty integer-valued numbers; non-numeric and non-integer cells counted and excluded) = 46,632; exact export string = 42,000 (separate Colab diagnostic, 18 Dec). The W3 raw mapping is **not** assumed, and W3 answers stay excluded from features | `raw_w3_choice_vs_clean_w13.agree_numeric`, `.agree_text`, `.missing_either` |
| E6 | ID-aligned clean W1–3 vs W4 `QID9` codes agree 69,059/82,320 (test–retest overlap of the target) | `w13_vs_w4_qid9.agree_text` |
| E7 | W4 `randDollarsString` == W3 `randDollarsString` for all 2058 pids → **not evidence of the W4 displayed price** | `prices.w3_equals_w4_string_pids` |
| E8 | W4 `randDollarsString_test`: `index:$amount` tokens, `;`-separated, junk prefix. **Distinct metrics:** all 40 keys present (repeats allowed) = 1,989 rows; each key exactly once = 1,946 rows (= token-crosscheck persons); complete rows with repeated keys = 43; 69 rows have missing keys; 62 rows have conflicting duplicated prices (sets can overlap). Earlier versions called the 1,989 figure `rows_complete_distinct` while computing the exactly-once count; this is corrected | `prices.w4_test.rows_all_keys_present`, `.rows_each_key_exactly_once`, `.rows_all_keys_present_with_repeats`, `.rows_with_missing`, `.rows_with_conflict` |
| E9 | Grouping by (TWIN_ID, index), cents-rounded, exactly one distinct amount: W4 `_test` 82,177/82,320 unambiguous (143 missing or conflicting); W3 string 82,243/82,320 | `prices.w4_test.ok`, `prices.w3.ok` |
| E10 | Each of the 40 indices has exactly 11 price levels including zero in both waves, with the same grid per index across waves | `prices.*.levels_per_index`, `*_include_zero`, `same_grid_w3_vs_w4_test` |

| E11 | Q3 addendum. `wave_split/chunks/wave_persona_chunk_*.parquet` (7 files, 2,058 pids); only `pid` and `wave4_Q_wave4_A` were read, and Answers were ignored. All 82,320 rendered `QID9_k` name a Table A4 product, but only **2,027** have k equal to the A4 index → no static QID→product map | `identity.cells_ok`, `identity.k_equals_a4_index` |
| E12 | Price-blind lookup: all 2,058 persons have exactly 40 questions, 40 unique QIDs, 40 distinct product names, 0 unmatched names. **Product coverage only**; answer linkage is a separate check (§3) | `identity.persons_40_questions`, `persons_verified`, `cells_unmatched` |
| E13 | Each price-token KEY's level set equals its own A4 grid (6 keys share a grid: 3 tied pairs) | `identity.key_grid_w4_test.*` |
| E14 | W4 `_test` on valid permutations (1,946 persons): k-th token key = rendered product in 77,840/77,840 cells; price agrees in 77,831/77,840. W3 legacy strings on complete permutations (1,979 persons): order and price agree in 79,160/79,160 | `identity.token_crosscheck_w4_test.*`, `identity.token_crosscheck_w3.*` |

| E15 | **External prepare-level check** (separate Colab CPU run, notebook `Twin2K_Colab_CPU_Audit.ipynb` cells 13–15, 18 Dec 2026, same revision). W1: `TWIN_ID` ↔ `pid`; raw `wave_1_labels_anonymized.csv` columns **Q11–Q24** vs clean QID11–24 decoded with the `wave1_3_persona_json` Options after HTML/space/case normalisation. 14 × 2,058 = 28,812 values: 0 missing, 0 mismatches, 0 codes with several labels. Split with salt `twin2k500-scr-v1` via `utils.unit_uniform`: role sizes [297, 382, 501, 878]. 40 eligible items; dev A4 rows [3, 6, 11, 15, 16, 17, 20, 21, 26, 35]. Dev × dev linkage (price-blind name join, 40/40 names and distinct QIDs per person; SelectedText vs `wave4_response` at (pid, QID9_k)): expected 6,790, observed 6,790; only (1, yes) = 2,894 and (2, no) = 3,896; no missing or unmapped cells | `data.EXTERNAL_PREPARE_EXPECTED` via `check_external_prepare` (report-only; never opens the gate; applicable only to this revision + config) |

E11–E15 are attributed to the **external CPU Colab audits** passed on by the coordinator. They could not be reproduced in the cloud build environment, because the chunk files are behind the blocked CDN. This pipeline's own real-data run on Colab CPU (§6) has since matched them. The same checks run on the synthetic fixture.

**Retraction.** An earlier working note in this session said that waves 1–3 contain no grocery purchase questions.
I based it on the authors' block documentation (`docs/intro/blocks/wave_{1,2,3}`), which lists no such block. E2
shows it is **wrong**. The note never reached a deliverable, and every W1–3 `QID9_*` field is now denied (§4).

## 3. Mapping person → product → price → answer

* **Canonical item** = Table A4 row 1..40 (`configs/tableA4_products.csv`, transcribed from arXiv:2505.17479v1 App. A.8, read at full text). Grids: 0–200% of the regular price in 20% steps, rounded half-up to cents (`identity.a4_grid`).
* **(pid, k) → item** from the rendered product **name** in that person's `wave4_Q_wave4_A` only (`identity.build_canonical_map`). A person is *verified* iff positions are 1..40, every name matches exactly one A4 row, and the 40 items are distinct. Ties on price (rows 4/34, 10/29, 14/15) are resolved by name. Rendered prices are parsed only to cross-check against tokens and are never used as inputs.
* **Cross-checks (outcome-free):** `token_order` + `crosscheck_tokens` (k-th token key = rendered item; price agreement); `key_grid_check` (each key's levels = own A4 grid). These are structural checks, not predictive scoring.
* **Answers:** clean W4 `QID9_k` → item via (pid, k) for verified persons only (`identity.remap_answers`; raises if two positions map to one item). Exclusions are counted in `prepare_status.json → remap_accounting`.
* **Linkage gate:** `prepare.verify_linkage_dev` compares the rendered-block `SelectedText` with the clean code on **dev pids × dev items only**, with a full accounting: expected, compared, true missing (both sides empty), one-sided, unmapped label, unmapped code, both disagreement directions, classes, and coverage. It refuses unless the map is exactly one Yes code and one No code, there are no one-sided or unmapped cells, ≥ 20 cells per class, ≥ 200 compared, coverage ≥ 0.95, and disagreement ≤ 0.1%. Otherwise `gate_open = False` and no answer is decoded. There is no 1/2 fallback. The external E15 counts are a comparison target only.
* **Test answers before unlock:** not decoded at all. `y_long` holds only dev pids × dev items. Eligibility uses non-empty-code counts (missingness) only.
* **Demographic decoding (Q1):** a code → label map per field, inferred from the raw W1 **labels** export (column = export tag `Q11…Q24`, cross-checked with the ImportId row when present). The label must be one of the unique catalogue entry's Options. Unknown, ambiguous or one-sided codes block the field, and any blocked field blocks all LLM runs. There is no positional guessing.
* **Instrument docs / catalogue text** is *one* rendering. The two renderings available locally are each internally coherent (40/40 names in A4, 40/40 prices on the named product's grid) but name the same product at the same index in only 3/40 (`docs/identity_rendering_check.csv`). This confirms the display-position reading. `configs/products_from_instrument_docs.csv` is kept for audit only and is not an identity source.
* **Displayed W4 price**: E2 stays disabled. §3 of PROTOCOL is a *proposed* dev-only diagnostic and cannot enable E2. Missing or conflicting tokens are flagged, never overwritten, and never used to filter truth.
* **Draft lock**: any split lock of the earlier schema is renamed `*.obsolete-*.json` without its pid lists being read (`prepare.invalidate_obsolete_lock`). Splits are now by canonical item.

## 4. Leakage controls

* Target wave: **4**. Target items: `QID9_1..40`.
* Denied in any profile, prompt or derived variable, by pattern, whatever the wave, after lower-casing and collapsing whitespace: `qid9_\d+` (includes the W3 repeat), `q295`, `choice` (covers `1_choice questions`), `rand ?dollars?`, `price`, `persona|summary`, `purchas|buy`. Enforced in `profiles.check_allowlist`; tested on 15 variant spellings, plus a test that perturbing only forbidden fields leaves profiles, prompts and keys byte-identical.
* Allowlist v1: the 14 wave-1 demographic items QID11–QID24 only, decoded with catalogue `Options`. In the real catalogue (downloaded) these have `source: wave1_3_persona_json` and `csv_columns: [QIDxx]`, and the lookup now uses `csv_columns`. All 14 real fields matched the raw W1 labels in the v1.4 real-data audit (§6). Overlap with W4 file columns is reported in `prepare_status.json`; values are always read from the W1–3 file.
* `full_persona` and persona summaries are never loaded.
* Profile text guard: rejects purchase-question phrasing and target product names (`profile_to_text`, `check_no_product_names`).

## 5. Counts by product and price

Outcome-free counts (valid/missing per item × role, per price level) come from `OutcomeGuard.counts_only` and the
`w4_test_level_count_range` field. **Not yet run on the real data.** On the fixture the code paths ran (`logs/fixture_dry_run/`).

## 6. What actually ran here

* RAN-LOCAL on **synthetic fixtures** only (software tests, not evidence): structural + identity audit, `check_external` (the real-data counts fail on the fixture by construction), split lock v3, dev linkage gate, dev price diagnostic, baselines, mock pilot, interruption and resume, and the notebook run twice.
* RAN-LOCAL on the **real catalogue** (outcome-free): rendering coherence check (`docs/identity_rendering_check.csv`).
* NOT run in the cloud build environment: anything on the real response CSVs or chunks (CDN blocked).
* Run on **Colab CPU, real data**, with `dist/colab_cpu_audit_cell.py` (v1.4 cell `9c0fb81d…`, 18 Dec 2026): structural checks 47/47, external prepare checks 16/16, decoding 14/14 fields, dev linkage 6,790/6,790 with 0 disagreements, gate open, test locked. It ran on the author's Colab account.

### Pre-unlock outcome safety (v1.4)
* The structural audit holds **no** code-frequency tables. It keeps only equality counts between code tables (text and numeric).
* Clean W4 codes become y at a single point, `identity.decode_codes`. Before an unlock, persons are restricted to dev pids and items to dev canonical products **before** that point. Test and reserve products are never decoded, not even transiently. The test `tests/test_decode_scope.py` spies at that point.
