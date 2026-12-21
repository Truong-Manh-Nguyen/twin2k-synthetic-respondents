"""Build notebooks/pilot_colab.ipynb with the project code embedded (base64 ZIP + sha256).

Also writes dist/scr_bundle.zip (same bytes) for the 'upload private ZIP' path.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["src", "configs", "fixtures/make_fixtures.py", "tests", "pyproject.toml"]


def write_lf(path: Path, text: str) -> None:
    """UTF-8 with LF on every platform (Windows defaults to cp1252 + CRLF, which changes the SHA-256)."""
    path.write_bytes(text.encode("utf-8"))


def make_bundle() -> bytes:
    """Same bytes on every platform: POSIX names and order, fixed create_system, no pip/pyc artefacts."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for inc in INCLUDE:
            p = ROOT / inc
            files = [p] if p.is_file() else sorted((x for x in p.rglob("*") if x.is_file()),
                                                           key=lambda x: x.relative_to(ROOT).parts)
            for f in files:
                if "__pycache__" in f.parts or f.suffix == ".pyc" or any(x.endswith(".egg-info") for x in f.parts):
                    continue
                zi = zipfile.ZipInfo(f.relative_to(ROOT).as_posix(), date_time=(2026, 12, 17, 0, 0, 0))
                zi.create_system = 3                 # Unix, also when built on Windows
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, f.read_bytes())
    return buf.getvalue()


SECRET_RES = [re.compile(p) for p in (r"hf_[A-Za-z0-9]{30,}", r"sk-[A-Za-z0-9_-]{20,}", r"ghp_[A-Za-z0-9]{30,}",
                                      r"AKIA[0-9A-Z]{16}", r"(?i)(HF_TOKEN|api_key|password)\s*=\s*['\"][^'\"]{8,}")]


def bundle_listing(bundle: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(bundle)) as z:
        return {n: hashlib.sha256(z.read(n)).hexdigest() for n in sorted(z.namelist())}


def secrets_scan(bundle: bytes, nb_text: str) -> list[str]:
    hits = []
    with zipfile.ZipFile(io.BytesIO(bundle)) as z:
        texts = {n: z.read(n).decode("utf-8", "ignore") for n in z.namelist()}
    texts["notebook(code cells, minus embedded b64)"] = re.sub(r'BUNDLE_B64 = \\?"[A-Za-z0-9+/=]+', "", nb_text)
    for n, t in texts.items():
        for r in SECRET_RES:
            if r.search(t):
                hits.append(f"{n}: {r.pattern}")
    return hits


MD_INTRO = """# Twin-2K-500 small-sample purchase-intent pilot — restartable Colab notebook

**Status: prepared before the pilot; every real-LLM step needs the approval record.**
This notebook runs the outcome-free data audit, canonical product identity (Table A4), the dev-only answer-linkage
check and, only if that check passes, the development baselines. The **real-LLM dev pilot is OFF by default**
(`SCR_RUN_GPU_PILOT=0`). It also needs `PILOT_APPROVAL.json` in the data folder (all checks = PASS, pre-pilot author decisions D2, D4–D10, D13 and the approved GPU (S2) recorded; template `configs/PILOT_APPROVAL_TEMPLATE.json`). Test outcomes stay locked (`OutcomeGuard`); the full
experiment is not run.

* Run top to bottom on a fresh runtime. Every step is idempotent: re-running skips finished work (checkpoints).
* **CPU path:** steps 0–7 (environment, code, data, audit + identity, split lock + dev linkage gate, dev-only
  price diagnostic, baselines) need no GPU.
* Product identity: `QID9_k` is the k-th *displayed* question. Each (person, k) is mapped to a Table A4 product from
  the rendered product **name** only (`wave_split` chunks, columns `pid` and `wave4_Q_wave4_A`). Rendered prices and
  Answers are never put in prompts.
* **GPU path:** steps 8–10 (model access, pilot, resume test, measurements). An A100 or L4 is recommended for Qwen3-8B in bf16.
* Project code is **embedded** (base64 ZIP, sha256-checked) or loaded from the private `scr_bundle.zip` you upload.
* No tokens are stored in this notebook. If a gated model needs a token, add `HF_TOKEN` in Colab *Secrets*.
* If the Hugging Face download fails, step 3 tells you which files to upload manually; nothing is assumed.
"""

CELL_CONFIG = r'''# Step 0 — settings (edit here only)
import os, sys, json, time, pathlib, subprocess
DATA_MODE   = os.environ.get("SCR_DATA_MODE", "hub")        # "hub" (download pinned revision), "upload" (manual files), "fixture" (synthetic software test)
REVISION    = "f883165a3026fde855dfd448e0cd16443ab257b6"
USE_DRIVE   = os.environ.get("SCR_USE_DRIVE", "1") == "1"        # keep checkpoints/outputs on Google Drive so a runtime reset can resume
RUN_GPU_PILOT = os.environ.get("SCR_RUN_GPU_PILOT", "0") == "1"   # real-LLM pilot: OFF until the author approves
PILOT_BACKEND = os.environ.get("SCR_BACKEND", "hf")   # "hf" (Qwen3-8B) or "mock" (software dry run)
BATCH_SIZE  = 8
AUTO_DOWNLOAD = os.environ.get("SCR_AUTO_DOWNLOAD", "0") == "1"   # default: no automatic browser download
CU_PER_HOUR = None    # optional: compute units/hour of this GPU, from Colab's Resources panel (for the budget table)
IN_COLAB = "google.colab" in sys.modules
if USE_DRIVE and IN_COLAB:
    from google.colab import drive; drive.mount("/content/drive")
    WORK = pathlib.Path("/content/drive/MyDrive/twin2k500_scr")
else:
    WORK = pathlib.Path(os.environ.get("SCR_WORK", "/content/twin2k500_scr" if IN_COLAB else "./scr_work"))
WORK.mkdir(parents=True, exist_ok=True)
CODE, DATA, OUT, CKPT = WORK / "code", WORK / "data" / "raw", WORK / "outputs", WORK / "checkpoints"
for p in (CODE, DATA, OUT, CKPT): p.mkdir(parents=True, exist_ok=True)
def log(event, **kw):
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **kw}
    with open(OUT / "notebook_log.jsonl", "a") as f: f.write(json.dumps(rec, default=str) + "\n")
    print(rec)
log("start", data_mode=DATA_MODE, revision=REVISION, work=str(WORK))
'''

CELL_HW = r'''# Step 1 — hardware check (GPU/VRAM, RAM, disk)
import shutil, platform
gpu = None
try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=20)
    gpu = out.stdout.strip() or None
except Exception as e:
    gpu = None
try:
    ram_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
except (AttributeError, ValueError, OSError):   # os.sysconf does not exist on Windows (local tests)
    ram_gb = None
disk_gb = shutil.disk_usage(str(WORK)).free / 1e9
HAS_GPU = bool(gpu)
log("hardware", gpu=gpu, ram_gb=ram_gb, free_disk_gb=round(disk_gb, 1), python=platform.python_version())
if not HAS_GPU: print("No GPU: CPU audit path only (steps 2-7).")
'''

CELL_ENV = r'''# Step 2 — environment
pkgs = ["pandas>=2.1", "numpy>=1.26", "pyyaml>=6", "huggingface_hub>=0.24", "pyarrow>=14", "matplotlib>=3.7"]
if HAS_GPU and RUN_GPU_PILOT and PILOT_BACKEND == "hf":
    pkgs += ["transformers>=4.51", "accelerate>=0.33"]     # Qwen3 needs transformers >= 4.51
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
import importlib.metadata as md
versions = {p: md.version(p) for p in ["pandas", "numpy", "PyYAML", "huggingface-hub", "pyarrow"] + (["transformers", "torch"] if HAS_GPU and PILOT_BACKEND == "hf" else [])}
log("environment", **versions)
'''

CELL_CODE = r'''# Step 3a — project code: uploaded private ZIP if present, else the embedded copy (sha256-checked)
import base64, hashlib, io, zipfile
BUNDLE_B64 = "@@BUNDLE_B64@@"
BUNDLE_SHA256 = "@@BUNDLE_SHA256@@"
uploaded = WORK / "scr_bundle.zip"
raw = uploaded.read_bytes() if uploaded.exists() else base64.b64decode(BUNDLE_B64)
sha = hashlib.sha256(raw).hexdigest()
src = "uploaded scr_bundle.zip" if uploaded.exists() else "embedded"
if src == "embedded": assert sha == BUNDLE_SHA256, "embedded bundle corrupted"
else: print("NOTE: uploaded bundle", "matches" if sha == BUNDLE_SHA256 else "DIFFERS FROM", "the embedded copy")
zipfile.ZipFile(io.BytesIO(raw)).extractall(CODE)
sys.path.insert(0, str(CODE / "src")); os.chdir(CODE)
import scr; from scr import data as D, parse
log("code", source=src, sha256=sha, embedded_sha256=BUNDLE_SHA256, in_sync=(sha == BUNDLE_SHA256), version=scr.__version__)
'''

CELL_DATA = r'''# Step 3b — data: pinned Hub revision, or manual upload, or synthetic fixture (software test only)
man = None
if DATA_MODE == "hub":
    try:
        man = D.fetch_minimal(DATA, revision=REVISION)
        log("download_ok", revision=man["revision"], files={k: v["repo_path"] for k, v in man["files"].items()})
    except Exception as e:
        log("download_failed", error=repr(e)[:500])
        print("Hub download failed. Switch DATA_MODE='upload' and put these files (any folder) under", DATA)
        print(json.dumps(dict(D.REQUIRED, **D.OPTIONAL), indent=1))
elif DATA_MODE == "upload":
    if IN_COLAB and not any(DATA.rglob("*.csv")):
        from google.colab import files
        up = files.upload()
        for name, content in up.items(): (DATA / name).write_bytes(content)
    man = D.manifest_from_local(DATA)
    log("upload_manifest", files={k: v["sha256"][:12] for k, v in man["files"].items()})
elif DATA_MODE == "fixture":
    sys.path.insert(0, str(CODE / "fixtures")); import make_fixtures
    DATA = WORK / "data" / "fixture"; make_fixtures.main(str(DATA), n=600, seed=7)
    man = D.manifest_from_local(DATA)
    log("fixture_data", note="SYNTHETIC DATA: software test only")
missing = [k for k in D.REQUIRED if not man or k not in man["files"]]
assert not missing, f"missing required files: {missing}"
assert any(k.startswith("chunk:") for k in man["files"]), "wave_split/chunks/wave_persona_chunk_*.parquet required (product identity)"
'''

CELL_AUDIT = r'''# Step 4 — CPU structural audit (outcome-free) + coordinator's external aggregate checks
import pandas as pd
from scr.prepare import DOC_PRODUCTS
b = D.load_bundle(man)
rep = D.run_structural_audit(b, pd.read_csv(DOC_PRODUCTS))
json.dump(rep, open(OUT / "audit_structural.json", "w"), indent=1, default=str)
chk = D.check_external(rep); chk.to_csv(OUT / "external_checks.csv", index=False)
display(chk) if "display" in dir() else print(chk.to_string())
idn = rep["identity"]
log("audit", external_pass=int(chk["pass"].sum()), external_total=len(chk),
    identity={k: idn.get(k) for k in ("persons", "persons_verified", "cells_ok", "cells_unmatched", "k_equals_a4_index")})
if DATA_MODE != "fixture" and not chk["pass"].all():
    print("WARNING: some external checks differ: record them; do not proceed silently.")
'''

CELL_PREP = r'''# Step 5 — split lock (pid-level, all waves) + context. Test outcomes remain locked.
import yaml
from scr.prepare import build_context
cfg = yaml.safe_load(open(CODE / "configs" / "experiment_v1.yaml")); cfg["lock_summary_path"] = str(OUT / "split_lock_summary.json")
ctx, status = build_context(b, cfg, WORK / "data")
json.dump(status, open(OUT / "prepare_status.json", "w"), indent=1, default=str)
log("prepare", lock_hash=ctx.lock["lock_hash"], role_sizes=ctx.lock["role_sizes"], products=ctx.lock["products"],
    gate_open=ctx.gate_open, linkage=status["linkage_dev"], remap=status.get("remap_accounting"),
    price_conditioned=status["price_conditioned_inference"])
if not ctx.gate_open:
    print("GATE CLOSED: dev answer linkage not verified. Steps 6-11 will not use outcomes. See prepare_status.json.")
'''

CELL_ATTR = r'''# Step 6 — DEV-ONLY price diagnostic (PROPOSED rule, protocol §3; descriptive, cannot enable E2)
if ctx.gate_open:
    dev_items = set(ctx.lock["products"]["dev_products"])          # canonical A4 rows; token key = A4 row
    yl = ctx.guard.outcomes(ctx.y_long, {"dev_frame", "dev_truth"}, dev_items)
    cells = {"w4_randDollarsString_test": parse.price_cells(b.raw_w4, "randDollarsString_test")[0],
             "w4_randDollarsString(=W3)": parse.price_cells(b.raw_w4, "randDollarsString")[0]}
    attr = D.price_attribution_test(yl, cells); attr.to_csv(OUT / "dev_price_attribution.csv", index=False)
    print(attr.to_string()); log("price_diagnostic_dev", diagnostic_favoured=attr.loc[attr["diagnostic_favoured"], "source"].tolist())
print("Whatever this shows, E2 (price-specific) stays DISABLED until the author accepts the evidence.")
'''

CELL_BASE = r'''# Step 7 — development baselines (dev products x dev split only)
from scr.pipeline import RunConfig, run_baselines, run_llm
from scr.evaluate import summarize
dcfg = cfg["design"]
rc_b = RunConfig(role="dev", ns=tuple(dcfg["ns"]), reps=dcfg["reps"], items=tuple(ctx.lock["products"]["dev_products"]),
                 base_seed=dcfg["base_seed"], shrink_fixed=tuple(dcfg["baselines"]["shrink_fixed"]),
                 shrink_dev_k=dcfg["baselines"]["shrink_dev_k"])
if ctx.gate_open:
    res = run_baselines(ctx, rc_b); overall, per, vrep = summarize(res)
    overall.to_csv(OUT / "dev_baseline_summary.csv", index=False); per.to_csv(OUT / "dev_baseline_per_product.csv", index=False)
    print(overall.round(4).to_string()); log("dev_baselines", rows=len(res), validation=vrep)
    from scr.pipeline import frame_truth_gap
    gap = frame_truth_gap(ctx, "dev", list(rc_b.items)); gap.to_csv(OUT / "dev_frame_vs_truth_gap.csv", index=False)
    log("dev_frame_vs_truth_gap", max_abs=float(gap["frame_vs_truth_gap"].abs().max()), n_frame=int(gap["n_frame"].iloc[0]))
'''

CELL_MODEL = r'''# Step 8 — model access check (no weights downloaded here). Token only from Colab Secrets.
HF_TOKEN = None
if IN_COLAB:
    try:
        from google.colab import userdata; HF_TOKEN = userdata.get("HF_TOKEN")
    except Exception: HF_TOKEN = None
if HF_TOKEN: os.environ["HF_TOKEN"] = HF_TOKEN          # in-memory only; never printed or saved
from huggingface_hub import model_info
access = {}
for mid in [cfg["models"]["primary"]["model_id"], cfg["models"]["secondary"]["model_id"]] + cfg["models"]["secondary"]["fallback_if_no_access"]:
    try:
        mi = model_info(mid); access[mid] = {"ok": True, "sha": mi.sha, "gated": getattr(mi, "gated", None)}
    except Exception as e:
        access[mid] = {"ok": False, "error": type(e).__name__}
json.dump(access, open(OUT / "model_access.json", "w"), indent=1); log("model_access", **{k: v["ok"] for k, v in access.items()})
'''

CELL_PILOT = r'''# Step 9 — pilot on DEV: n=5,20 · 2 dev products · 2 reps · 10 profiles. Checkpointed; safe to re-run.
try:
    import torch
except ImportError:
    torch = None
pc = cfg["pilot"]
rc = RunConfig(role="dev", ns=tuple(pc["ns"]), reps=pc["reps"], items=tuple(ctx.lock["products"]["dev_products"][:pc["n_items"]]),
               K=pc["K"], base_seed=dcfg["base_seed"], ckpt_dir=str(CKPT), batch_items=BATCH_SIZE,
               combo_lambdas=tuple(dcfg["combo_lambda_grid"]))
assert ctx.gate_open, "gate closed: no pilot"
if PILOT_BACKEND == "hf" and not (HAS_GPU and RUN_GPU_PILOT):
    raise SystemExit("Real-LLM pilot not enabled (needs GPU and SCR_RUN_GPU_PILOT=1 after author approval).")
if PILOT_BACKEND == "hf":
    from scr.guard import pilot_approval_problems
    _ap = WORK / "data" / "PILOT_APPROVAL.json"
    _probs = pilot_approval_problems(json.loads(_ap.read_text()) if _ap.exists() else None, ctx.lock,
                                     {**status, "data_mode": DATA_MODE, "gpu": gpu})
    log("pilot_gate", ok=not _probs, problems=_probs)
    if _probs:
        raise SystemExit("Real-LLM pilot blocked: " + "; ".join(_probs))
    from scr.costing import design_calls
    _c = design_calls(pc["ns"], pc["reps"], pc["K"], pc["n_items"])
    print(f"Pilot size: {_c['profile']} profile records, {_c['decision']} decision records (before retries). "
          "Expected wall time on L4/A100: well under 1 h incl. ~16 GB weight download (not measured yet).")
    from scr.backends import TransformersBackend
    m = cfg["models"]["primary"]
    _rec = json.loads(_ap.read_text())                    # approved model commit and precision only
    t0 = time.time()
    be = TransformersBackend(_rec["model_id"], _rec["model_revision"], _rec["dtype"], False, m["enable_thinking"],
                             m["max_new_tokens_profile"], m["max_new_tokens_decision"], m["temperature"], m["top_p"], BATCH_SIZE)
    from scr.guard import pilot_runtime_problems
    _rp = pilot_runtime_problems(_rec, be); log("pilot_runtime_check", ok=not _rp, problems=_rp)
    if _rp:
        raise SystemExit("Real-LLM pilot blocked after load (no generation done): " + "; ".join(_rp))
    load_s = time.time() - t0; slug = _rec["model_id"].replace("/", "__") + "@" + _rec["model_revision"][:10]
    torch.cuda.reset_peak_memory_stats()
else:
    from scr.backends import MockBackend
    be, slug, load_s = MockBackend(), "mock-v1", 0.0
    print("MOCK backend: software dry run only; numbers are not model results.")
est, diag, timing = run_llm(ctx, rc, be, slug)
timing.update(model_load_seconds=load_s, backend=slug, is_mock=getattr(be, "is_mock", False),
              peak_vram_gb=(torch.cuda.max_memory_allocated() / 1e9 if torch is not None and torch.cuda.is_available() else None),
              decoding=(be.decoding_params() if hasattr(be, "decoding_params") else None))
json.dump(timing, open(OUT / f"pilot_timing_{slug.replace('@','_')}.json", "w"), indent=1, default=str)
est.to_csv(OUT / "pilot_estimates.csv", index=False); diag.to_csv(OUT / "pilot_diagnostics.csv", index=False)
print(diag.to_string()); log("pilot_done", **{k: v for k, v in timing.items() if k != "decoding"})
'''

CELL_RESUME = r'''# Step 10 — restart test: re-running must make ZERO new model calls and give identical estimates
calls = {"n": 0}
orig = be.generate
def counting(*a, **k):
    calls["n"] += 1; return orig(*a, **k)
be.generate = counting
est2, _, t2 = run_llm(ctx, rc, be, slug)
be.generate = orig
same = est.drop(columns=[]).reset_index(drop=True).equals(est2.reset_index(drop=True))
log("resume_check", new_generate_calls=calls["n"], identical_estimates=bool(same), duplicates_on_load=t2["store_duplicates_on_load"])
assert calls["n"] == 0 and same
print("To test a real interruption: Runtime > Interrupt during step 9, then re-run steps 0-9 (Drive keeps checkpoints).")
if USE_DRIVE and IN_COLAB:
    os.sync(); time.sleep(5)          # give Drive FUSE time to upload the appended checkpoint lines
'''

CELL_EXPORT = r'''# Step 11 — export aggregate report (no raw data, no profiles, no checkpoints)
from scr.evaluate import summarize
import shutil
if "est" in globals() and "rc" in globals():
    allr = pd.concat([run_baselines(ctx, rc), est], ignore_index=True)
    s, _, vrep = summarize(allr); log("pilot_validation", **vrep); s.to_csv(OUT / "pilot_summary_dev.csv", index=False); print(s.round(4).to_string())
# budget (from this run's MEASURED timing; skipped on a fully cached re-run) + figures
from scr.costing import budget_table
if "allr" not in globals():
    log("budget_report_skipped", reason="no pilot in this session")
else:
  try:
      bt = budget_table(timing, dcfg, cfg["n_dev_products"], cfg["n_test_products"], gens2_subdesign={"ns": [5, 20], "reps": 10},
                        load_hours_per_model=timing.get("model_load_seconds", 0) / 3600, cu_per_hour=CU_PER_HOUR)
      bt.to_csv(OUT / "budget_gpu_hours.csv", index=False); print(bt.round(2).to_string())
      log("budget", mock=bool(bt["source_is_mock"].any()), gpu_hours_1model_B0=float(bt.iloc[0]["gpu_hours_with_safety"]))
  except ValueError as e:
      log("budget_skipped", reason=str(e))
  try:
      import matplotlib  # noqa: F401
      from scr.report import write_all
      lab = "MOCK BACKEND (software test, not results)" if timing.get("is_mock") else f"DEV PILOT {slug} (K={rc.K}; feasibility only)"
      log("report", **write_all(allr, OUT / "report", lab, ["ai_only_B0", "combo_B0_l0.25", "synthcorr_B0", "shrink_fixed", "shrink_devprior"], diag))
  except ImportError:
      log("report_skipped", reason="matplotlib not installed")
keep = [p for p in OUT.rglob("*") if p.suffix in (".json", ".csv", ".jsonl", ".log", ".png")]
zpath = WORK / f"pilot_report_{time.strftime('%Y%m%d_%H%M')}.zip"
with zipfile.ZipFile(zpath, "w") as z:
    for p in keep: z.write(p, str(p.relative_to(OUT)))
log("export", zip=str(zpath), files=[p.name for p in keep])
import hashlib
print(f"ZIP kept at: {zpath}\nZIP sha256: {hashlib.sha256(zpath.read_bytes()).hexdigest()}")
if AUTO_DOWNLOAD and IN_COLAB:                       # default off: no automatic browser download
    from google.colab import files; files.download(str(zpath))
print("With Drive, checkpoints are already appended + fsynced; the ZIP is in the work folder.")
'''


def build():
    bundle = make_bundle()
    (ROOT / "dist").mkdir(exist_ok=True)
    (ROOT / "dist" / "scr_bundle.zip").write_bytes(bundle)
    b64 = base64.b64encode(bundle).decode()
    sha = hashlib.sha256(bundle).hexdigest()
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}}
    cells = [nbf.v4.new_markdown_cell(MD_INTRO)]
    for c in (CELL_CONFIG, CELL_HW, CELL_ENV, CELL_CODE.replace("@@BUNDLE_B64@@", b64).replace("@@BUNDLE_SHA256@@", sha),
              CELL_DATA, CELL_AUDIT, CELL_PREP, CELL_ATTR, CELL_BASE, CELL_MODEL, CELL_PILOT, CELL_RESUME, CELL_EXPORT):
        cells.append(nbf.v4.new_code_cell(c))
    nb.cells = cells
    out = ROOT / "notebooks" / "pilot_colab.ipynb"
    write_lf(out, nbf.writes(nb) + "\n")
    hits = secrets_scan(bundle, out.read_text(encoding="utf-8"))
    if hits:
        raise SystemExit(f"secret-like strings found, notebook not usable: {hits}")
    write_lf(ROOT / "dist" / "bundle_sync.json", json.dumps(
        {"bundle_sha256": sha, "files": bundle_listing(bundle), "notebook_sha256": hashlib.sha256(out.read_bytes()).hexdigest()},
        indent=1) + "\n")
    print(out, "bundle sha256", sha, "bytes", len(bundle))
    return out, sha


if __name__ == "__main__":
    build()
