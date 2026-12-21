# GPU dev pilot runbook — Qwen3-8B, branch B0, Colab Pro (prepared 18 Dec 2026; NOT authorised yet)

**Do not start until all four hold:**
1. The protocol and code check (`qc1_verdict` in the approval record) = PASS.
2. The real-data CPU audit (`dist/colab_cpu_audit_cell.py`, hub mode) has been checked independently and passes.
3. The pre-pilot author decisions D2, D4–D10, D13 and the GPU (S2 = L4) are recorded. They were provisionally approved on 18 Dec. The deferred decisions D3, D11, D12, D14, S1 and S3 are needed only at the protocol freeze.
4. `PILOT_APPROVAL.json` has been written: every field filled, none null or placeholder; `gpu` is `L4` (exact model, so L40S does not count); `data_revision` is the pinned revision; `lock_hash` and `real_cpu_audit_zip_sha256` come from the independently checked audit; `model_id` is `Qwen/Qwen3-8B` with a 40-hex `model_revision`; `dtype` is `bfloat16`; `branch` is `B0`. It stays PENDING until then.

The notebook **and the CLI** enforce item 4 (`guard.pilot_approval_problems`) before any model is loaded. After loading and before any generation, `guard.pilot_runtime_problems` checks that the loaded commit and the verified precision equal the approval. It refuses to call the model if the record is missing or incomplete, if the linkage gate is closed, if decoding is unverified, or if the data are fixtures. The pilot is **dev only**; test outcomes stay locked. Pilot numbers are for feasibility and cost only.

## 1. What the pilot runs
Dev role, 2 dev products, n ∈ {5, 20}, 2 reps, K = 10. That is 40 profile records and 180 decision records (80 synthetic plus 100 real-profile f_real), before retries. Then:
* a resume test: a re-run must make 0 new calls and give identical estimates;
* a measured timing file;
* the budget table for the main design;
* the aggregate export zip.

## 2. GPU requirements
| GPU (Colab) | Fits Qwen3-8B bf16? | Note |
|---|---|---|
| A100 40/80 GB | yes | fastest; highest compute-unit rate |
| L4 24 GB | yes (weights ≈ 16.4 GB plus KV cache ≈ 3 GB at batch 8) | bf16 supported; **recommended for the pilot** (lower rate) |
| T4 16 GB | **no** in bf16 (no bf16 support, too little memory) | 4-bit would change the model, so it needs an author decision; not allowed by default |

Also needed: about 20 GB free disk for the HF cache in `/content` (not Drive). **High-RAM is allowed by the author**; it is recommended so that loading 16 GB of weights does not strain the standard RAM.

## 3. Time and compute units (PRIOR, unmeasured — replaced by the pilot's own timing)
These are rough figures for HF `generate` with batch 8 (bf16; about 120 output tokens per profile; about 1.8k input tokens per profile prompt and about 190 per decision prompt, taken from mock token counts).

| Step | L4 | A100 |
|---|---|---|
| Steps 0–7 (data, audit, lock, baselines; CPU work on the GPU runtime) | ~10 min | ~10 min |
| Weight download (≈ 16 GB) and load | 5–10 min | 3–8 min |
| Pilot generation (40 profiles, 180 decisions) | ~2–5 min | ~1–2 min |
| Resume test and export | ~2 min | ~2 min |
| **Total wall time** | **~20–30 min** | **~15–25 min** |

Compute units = hours × the runtime's rate. Read the rate in Colab (Resources panel) and enter it as `CU_PER_HOUR` in step 0, so the budget table shows compute units. Rates are not hard-coded because Colab changes them. As a rough guide only: an L4 costs a few units per hour and an A100 roughly 2–3× more. On that basis the pilot costs a few units.

**Main design, prior (one model, B0, dev + test + sub-design ≈ 34,000 profile and 398,000 decision calls):** on the order of 15–30 L4-hours or 5–10 A100-hours. That may use a large share of a monthly Colab Pro allowance. Section 9 of the protocol says how to scale down (reps or K) **before** test is opened. The pilot's measured budget table (`budget_gpu_hours.csv`) replaces this prior, and the author decides the main-run size from it.

## 4. Procedure (coordinator)
1. Runtime → Change runtime type → **L4**, High-RAM on. (A100 only if the approval record says A100.) Open `notebooks/pilot_colab.ipynb`.
2. Step 0:
   * `DATA_MODE="hub"`;
   * `USE_DRIVE=1` (checkpoints and outputs go to `MyDrive/twin2k500_scr/`);
   * `RUN_GPU_PILOT=1` only after the four conditions above;
   * optionally `CU_PER_HOUR`.
3. Put the filled-in `PILOT_APPROVAL.json` (with `gpu: "L4"`; the notebook stops if the runtime GPU differs) (template: `configs/PILOT_APPROVAL_TEMPLATE.json`) at `MyDrive/twin2k500_scr/data/PILOT_APPROVAL.json`. Its `lock_hash` must equal the one the notebook prints in step 5.
4. Qwen3-8B is not gated, so no token is needed. Never paste a token into the notebook. If one is ever needed, use Colab Secrets (`HF_TOKEN`).
5. Run all cells. Step 9 prints `pilot_gate` and stops with a list of problems if anything is missing.
6. When it finishes, `pilot_report_*.zip` stays in the work folder on Drive. There is **no automatic download** (`SCR_AUTO_DOWNLOAD=1` turns it on). The notebook prints its path and sha256. Return the zip, its sha256 and `notebook_log.jsonl`.

## 5. Checkpointing, automatic resume, disconnection
* Every generated record is appended to JSONL on Drive (`checkpoints/…`) and fsynced. A sidecar `.meta.json` holds the run fingerprint: model and commit, prompt version, data manifest, config hash, decoding parameters including batch size. A different fingerprint refuses to append, so runs never mix. A torn last line is detected and dropped.
* After a disconnect, idle timeout or runtime reset: reconnect, keep the same settings, and run all cells again. Drive is remounted, and the data, lock and checkpoints are found. Finished records are skipped, so only missing ones are generated. The notebook then repeats the resume test (0 new calls once everything is done).
* The lock is never rewritten. If anything about the data or config changed, prepare stops instead of re-splitting.
* For a fixed batch layout, sampling is seeded per batch. After a mid-run interruption the remaining records are regenerated with their own seeds. They are valid, but not necessarily bit-identical to an uninterrupted run. This is recorded, not hidden.
* Keep the tab open. Colab Pro can still disconnect idle sessions, and with checkpointing on Drive that costs only re-run time.
* Safe stop: interrupt (Runtime → Interrupt) at any time. Appended records are already on Drive. Wait about 10 seconds for Drive sync before you close the runtime.

## 6. Afterwards
The author sets the main-run size from the measured budget. Then comes the protocol freeze (`guard.freeze_protocol(..., decisions=…)`, which needs every decision final), and only after that the main dev run. Test stays locked until a complete unlock record exists.

## 7. CPU check of the real backend code (done here, software only)
`tools/smoke_hf_backend_tiny.py` builds a tiny random-weight Qwen3 offline. It runs the real `TransformersBackend` through `run_llm` on fixtures. It checks the `enable_thinking=False` rendering, seeded sampling, P(YES) from raw logits, and checkpoint resume (0 new calls, identical). The outputs are noise; this is not evidence about Qwen3-8B.
