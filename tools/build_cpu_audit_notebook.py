"""Build notebooks/colab_cpu_audit.ipynb: minimal, outcome-safe CPU audit for Colab.

Public data only (anonymous download at the pinned revision), no Drive, no secrets, no model, no pilot.
Always exports a small aggregate ZIP (prepare_status.json, external_checks.csv, profile_decoding_fields.csv,
linkage_dev.json, run_log.jsonl), also when the gate or a check fails. The split lock is computed in a temporary
folder and NOT exported (only its hash and role sizes are reported).
"""
from __future__ import annotations

import base64
import hashlib
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_notebook import make_bundle, secrets_scan, write_lf   # noqa: E402

MD = """# Twin-2K-500 — minimal CPU audit. No model, no Drive, no secrets, no pilot

Run all cells on a **CPU** runtime. Uses only public files from the pinned dataset revision (anonymous download).
Outcome safety: no Yes/No rate is computed; answers are decoded only for **dev persons × dev products** inside
the linkage check; test outcomes are never decoded. Output: one ZIP with aggregate files only — send it to the
coordinator. It is produced **even if a check or the gate fails** (the failure is in the files).
Fixture mode (`SCR_DATA_MODE=fixture`) runs the same cells on synthetic data for software testing.
"""

CELLS = [r'''# 1 — settings and code (embedded bundle, sha256-checked)
import os, sys, json, time, pathlib, subprocess, base64, hashlib, io, zipfile, tempfile, traceback
DATA_MODE = os.environ.get("SCR_DATA_MODE", "hub")       # "hub" (public, anonymous) or "fixture" (synthetic)
REVISION = "f883165a3026fde855dfd448e0cd16443ab257b6"
WORK = pathlib.Path(os.environ.get("SCR_WORK", "/content/scr_cpu_audit" if "google.colab" in sys.modules else "./scr_cpu_audit"))
AUTO_DOWNLOAD = os.environ.get("SCR_AUTO_DOWNLOAD", "0") == "1"   # default: NO browser download; ZIP stays on the runtime
RUN_ID = time.strftime("%Y%m%d_%H%M%S") + "_" + os.urandom(3).hex()
RUN_DIR = WORK / "runs" / RUN_ID; OUT = RUN_DIR / "export"     # fresh folder per run: no stale outputs from earlier runs
OUT.mkdir(parents=True, exist_ok=False)
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"): os.environ.pop(k, None)   # anonymous: never use a credential
def log(event, **kw):
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **kw}
    with open(OUT / "run_log.jsonl", "a") as f: f.write(json.dumps(rec, default=str) + "\n")
    print(rec)
BUNDLE_B64 = "@@B64@@"
BUNDLE_SHA256 = "@@SHA@@"
raw = base64.b64decode(BUNDLE_B64); assert hashlib.sha256(raw).hexdigest() == BUNDLE_SHA256
import shutil
CODE = WORK / f"code_{BUNDLE_SHA256[:16]}"                     # code folder bound to this bundle, re-extracted fresh
shutil.rmtree(CODE, ignore_errors=True); zipfile.ZipFile(io.BytesIO(raw)).extractall(CODE)
for m in [m for m in sys.modules if m == "scr" or m.startswith("scr.") or m == "make_fixtures"]:
    del sys.modules[m]                                          # repeated run in the same kernel: never reuse old modules
sys.path[:] = [x for x in sys.path if not x.startswith(str(WORK))]   # drop code paths of earlier runs
sys.path.insert(0, str(CODE / "src"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas>=2.1", "numpy>=1.26", "pyyaml>=6", "pyarrow>=14",
                "huggingface_hub>=0.24"], check=True)
import scr; from scr import data as D
assert pathlib.Path(scr.__file__).resolve().is_relative_to(CODE.resolve()), "stale scr module"
log("start", data_mode=DATA_MODE, revision=REVISION, bundle_sha256=BUNDLE_SHA256, version=scr.__version__, run_id=RUN_ID)
STATUS = {"bundle_sha256": BUNDLE_SHA256, "data_mode": DATA_MODE, "run_id": RUN_ID, "errors": []}
''', r'''# 2 — data (public files at the pinned revision; nothing else)
man = None
try:
    if DATA_MODE == "hub":
        man = D.fetch_minimal(WORK / "data", revision=REVISION, token=False)
    elif DATA_MODE == "fixture":
        sys.path.insert(0, str(CODE / "fixtures")); import make_fixtures
        make_fixtures.main(str(WORK / "data"), n=600, seed=7); man = D.manifest_from_local(WORK / "data")
    else:
        raise ValueError(f"unknown DATA_MODE {DATA_MODE!r}")
    STATUS["files"] = {k: {"repo_path": v["repo_path"], "sha256": v["sha256"], "bytes": v["bytes"]} for k, v in man["files"].items()}
    STATUS["optional_present"] = {k: (k in man["files"]) for k in D.OPTIONAL}
    STATUS["n_chunks"] = sum(k.startswith("chunk:") for k in man["files"])
    log("data", n_files=len(man["files"]), n_chunks=STATUS["n_chunks"], optional=STATUS["optional_present"])
except Exception as e:
    STATUS["errors"].append({"step": "data", "error": repr(e)[:800]}); log("data_failed", error=repr(e)[:800])
''', r'''# 3 — structural audit + coordinator's external checks (outcome-free)
import pandas as pd
b = None
try:
    b = D.load_bundle(man)
    rep = D.run_structural_audit(b)
    chk = D.check_external(rep); chk.to_csv(OUT / "external_checks.csv", index=False)
    STATUS["external_checks"] = {"pass": int(chk["pass"].sum()), "total": int(len(chk)),
                                 "failed": chk.loc[~chk["pass"], "check"].tolist()}
    STATUS["identity"] = rep.get("identity")
    log("audit", **STATUS["external_checks"])
except Exception as e:
    STATUS["errors"].append({"step": "audit", "error": repr(e)[:800], "trace": traceback.format_exc()[-1500:]})
    log("audit_failed", error=repr(e)[:800])
''', r'''# 4 — prepare: identity, 14-field decoding check, split (temporary, not exported), dev-only linkage gate
import yaml
from scr.prepare import build_context
from scr.profiles import DEFAULT_ALLOWLIST, build_profiles
cfg = yaml.safe_load(open(CODE / "configs" / "experiment_v1.yaml")); cfg["lock_summary_path"] = None
if b is not None:
    try:   # decoding report on its own, so it is exported even if prepare stops later
        _, _, dec = build_profiles(b.w13, DEFAULT_ALLOWLIST, b.catalog, None, b.raw_w1_labels, b.raw_w1_importids,
                                   cfg.get("w1_label_columns"))
        rows = [{"qid": q, **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in f.items()}}
                for q, f in dec["fields"].items()]
        pd.DataFrame(rows).to_csv(OUT / "profile_decoding_fields.csv", index=False)
        STATUS["profile_decoding_summary"] = {k: dec[k] for k in ("all_ok", "n_fields_ok", "n_fields", "codes_complete_pids")}
        STATUS["profile_decoding_summary"]["label_sources"] = sorted({f["label_source"] for f in dec["fields"].values()})[:3]
        log("decoding", **STATUS["profile_decoding_summary"])
    except Exception as e:
        STATUS["errors"].append({"step": "decoding", "error": repr(e)[:800]})
    try:
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="scr_lock_"))      # lock with pid lists stays here
        ctx, st = build_context(b, cfg, tmp)
        st["lock_public"] = {"lock_hash": ctx.lock["lock_hash"], "schema": ctx.lock["schema"],
                             "role_sizes": ctx.lock["role_sizes"], "products": ctx.lock["products"]}
        STATUS["prepare"] = st
        json.dump(st.get("linkage_dev"), open(OUT / "linkage_dev.json", "w"), indent=1, default=str)
        xp = D.check_external_prepare(st, ctx.lock, cfg, man.get("revision"))   # report-only, never gates
        xp.to_csv(OUT / "external_prepare_checks.csv", index=False)
        STATUS["external_prepare_checks"] = {"applicable": bool(xp["applicable"].all()), "pass": int(xp["pass"].sum()),
                                             "total": int(len(xp)), "failed": xp.loc[~xp["pass"], "check"].tolist()}
        log("prepare", gate_open=st["gate_open"], linkage_verified=st["linkage_dev"]["verified"],
            reasons=st["linkage_dev"]["reasons"], decoding_all_ok=st["profile_decoding"]["all_ok"], lock_hash=ctx.lock["lock_hash"])
    except Exception as e:
        STATUS["errors"].append({"step": "prepare", "error": repr(e)[:800], "trace": traceback.format_exc()[-1500:]})
        log("prepare_failed", error=repr(e)[:800])
''', r'''# 5 — export (aggregate files only) — always runs; prints a shareable summary
_p = STATUS.get("prepare") or {}; _l = _p.get("linkage_dev") or {}
import pandas as pd
_why = "not run: " + (", ".join(e["step"] for e in STATUS["errors"]) or "unknown") + " failed"
if not (OUT / "external_checks.csv").exists():          # required files exist even when an earlier step failed
    pd.DataFrame([{"check": k, "expected": v, "observed": _why, "pass": False}
                  for k, v in D.EXTERNAL_EXPECTED.items()]).to_csv(OUT / "external_checks.csv", index=False)
if not (OUT / "profile_decoding_fields.csv").exists():
    from scr.profiles import DEFAULT_ALLOWLIST
    pd.DataFrame([{"qid": q, "field": f, "verdict": "NOT_RUN", "reason": _why}
                  for q, f in DEFAULT_ALLOWLIST.items()]).to_csv(OUT / "profile_decoding_fields.csv", index=False)
if not (OUT / "external_prepare_checks.csv").exists():
    pd.DataFrame([{"check": k, "expected": json.dumps(v), "observed": _why, "applicable": False, "pass": False}
                  for k, v in D.EXTERNAL_PREPARE_EXPECTED.items()]).to_csv(OUT / "external_prepare_checks.csv", index=False)
SUMMARY = {"bundle_sha256": BUNDLE_SHA256[:16], "run_id": RUN_ID, "data_mode": DATA_MODE, "n_chunks": STATUS.get("n_chunks"),
           "optional_present": STATUS.get("optional_present"), "external_checks": STATUS.get("external_checks"),
           "external_prepare_checks": STATUS.get("external_prepare_checks"),
           "identity": {k: (STATUS.get("identity") or {}).get(k) for k in ("persons", "persons_verified", "cells_ok", "cells_unmatched", "k_equals_a4_index")},
           "decoding": STATUS.get("profile_decoding_summary"),
           "linkage_dev": {k: _l.get(k) for k in ("verified", "n_expected", "compared", "both_missing", "label_only", "code_only",
                                                   "label_unmapped", "coverage", "codes_seen", "class_counts_label",
                                                   "disagree_label_yes_code_no", "disagree_label_no_code_yes", "reasons")},
           "gate_open": _p.get("gate_open"), "joint_complete_counts": _p.get("joint_complete_counts"),
           "price_sensitivity_tv": {k: ({kk: v.get(kk) for kk in ("tv_dev_products_max", "tv_dev_products_median", "tv_all40_max", "tv_all40_median", "legacy_all_tokens_tv_dev_products_max", "legacy_all_tokens_tv_dev_products_median", "cells_conflict_excluded", "error")} if isinstance(v, dict) else v)
                                    for k, v in ((_p.get("price_sensitivity") or {}).get("sources") or {}).items()},
           "lock_hash": (_p.get("lock_public") or {}).get("lock_hash"), "test_unlocked": _p.get("test_unlocked"),
           "errors": [{"step": e["step"], "error": e["error"][:300]} for e in STATUS["errors"]]}
json.dump(SUMMARY, open(OUT / "SUMMARY.json", "w"), indent=1, default=str)
json.dump(STATUS, open(OUT / "prepare_status.json", "w"), indent=1, default=str)
log("export", files=sorted(p.name for p in OUT.iterdir()), n_errors=len(STATUS["errors"]))
z = RUN_DIR / f"cpu_audit_{RUN_ID}.zip"
with zipfile.ZipFile(z, "w") as zf:
    for p in sorted(OUT.iterdir()): zf.write(p, p.name)
ZIP_SHA256 = hashlib.sha256(z.read_bytes()).hexdigest()
print("\n===== AGGREGATE SUMMARY (safe to share) =====\n" + json.dumps(SUMMARY, indent=1, default=str))
print(f"\nZIP kept on this runtime: {z}\nZIP bytes: {z.stat().st_size}\nZIP sha256: {ZIP_SHA256}\nrun_id: {RUN_ID}")
if AUTO_DOWNLOAD and "google.colab" in sys.modules:
    from google.colab import files; files.download(str(z))
''']


def build():
    bundle = make_bundle()
    sha = hashlib.sha256(bundle).hexdigest()
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                   "colab": {"provenance": []}}
    nb.cells = [nbf.v4.new_markdown_cell(MD)] + [
        nbf.v4.new_code_cell(c.replace("@@B64@@", base64.b64encode(bundle).decode()).replace("@@SHA@@", sha)) for c in CELLS]
    out = ROOT / "notebooks" / "colab_cpu_audit.ipynb"
    write_lf(out, nbf.writes(nb) + "\n")
    hits = secrets_scan(bundle, out.read_text(encoding="utf-8"))
    if hits:
        raise SystemExit(f"secret-like strings: {hits}")
    print(out, "bundle", sha)
    return out, sha


if __name__ == "__main__":
    build()
