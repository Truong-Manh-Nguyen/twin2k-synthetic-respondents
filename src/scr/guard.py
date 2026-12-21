"""Outcome guard: test-role / test-product outcomes cannot be read before an author unlock record.

Two plain JSON records, checked field by field. Neither is a cryptographic signature.

* ``protocol_freeze.json`` (written once by the author with ``freeze_protocol``): binds the sha256 of the
  frozen PROTOCOL file to the existing ``lock_hash``. The split lock itself is NOT rewritten by a freeze,
  so the path protocol null -> frozen keeps every role, product and sample unchanged.
* ``UNLOCK_TEST.json``: non-empty ``approved_by`` and ``date``; ``qc1_verdict == qc2_verdict == "PASS"``;
  ``lock_hash`` equal to the (re-verified) lock; ``protocol_sha256`` equal to the freeze record's.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from .splits import compute_lock_hash, verify_lock
from .utils import atomic_write_json, sha256_file, stable_hash

TEST_ROLES = {"test_frame", "test_truth"}


class LockedOutcomeError(PermissionError):
    pass


def _record_hash(rec: dict) -> str:
    return stable_hash({k: v for k, v in rec.items() if k != "record_hash"})


# Author decisions. PILOT: must be resolved before any real-model call (they change
# what the model is asked or how calls are made). DEFERRED: may wait until after the pilot, but must be FINAL
# (not provisional) before the protocol freeze, i.e. before the main dev run and long before any test unlock.
PILOT_DECISIONS = ("D2", "D4", "D5", "D6", "D7", "D8", "D9", "D10", "D13", "S2")
DEFERRED_DECISIONS = ("D3", "D11", "D12", "D14", "S1", "S3")
PILOT_OK = ("confirmed", "confirmed_provisional_subject_to_qc1", "changed")
FINAL_OK = ("confirmed", "changed")


def freeze_decision_problems(decisions: dict | None) -> list[str]:
    d = decisions or {}
    bad = [k for k in PILOT_DECISIONS + DEFERRED_DECISIONS if d.get(k) not in FINAL_OK]
    return [f"decisions not final before freeze: {bad}"] if bad else []


def freeze_protocol(lock: dict, protocol_path: str | Path, out_path: str | Path, frozen_by: str, date: str,
                    *, decisions: dict) -> dict:
    """Author action (not run by the assistant on real data). Refuses to overwrite a different record.
    Every author decision (pilot and deferred) must be final ('confirmed' or 'changed')."""
    if not str(frozen_by).strip() or not str(date).strip():
        raise ValueError("frozen_by and date are required")
    bad = freeze_decision_problems(decisions)
    if bad:
        raise ValueError(bad[0])
    rec = {"lock_hash": lock["lock_hash"], "protocol_file": Path(protocol_path).name,
           "protocol_sha256": sha256_file(protocol_path), "frozen_by": frozen_by, "date": date,
           "decisions": {k: decisions[k] for k in PILOT_DECISIONS + DEFERRED_DECISIONS}}
    rec["record_hash"] = _record_hash(rec)
    out_path = Path(out_path)
    if out_path.exists():
        old = json.loads(out_path.read_text())
        if old != rec:
            raise RuntimeError(f"refusing to overwrite existing protocol freeze {out_path}")
        return old
    atomic_write_json(out_path, rec)
    return rec


def freeze_problems(lock: dict, rec: dict | None) -> list[str]:
    if not rec:
        return ["no protocol freeze record"]
    p = []
    if rec.get("record_hash") != _record_hash(rec):
        p.append("freeze record edited (record_hash mismatch)")
    if rec.get("lock_hash") != lock.get("lock_hash") or compute_lock_hash(lock) != lock.get("lock_hash"):
        p.append("freeze record not bound to this (valid) lock")
    for f in ("protocol_sha256", "frozen_by", "date"):
        if not str(rec.get(f, "")).strip():
            p.append(f"freeze record missing {f}")
    p += freeze_decision_problems(rec.get("decisions"))
    return p


def unlock_problems(lock: dict, u: dict, freeze: dict | None = None) -> list[str]:
    p = list(freeze_problems(lock, freeze))
    for f in ("approved_by", "date"):
        if not str(u.get(f, "")).strip():
            p.append(f"missing {f}")
    for f in ("qc1_verdict", "qc2_verdict"):
        if u.get(f) != "PASS":
            p.append(f"{f} != PASS")
    if u.get("lock_hash") != lock.get("lock_hash"):
        p.append("lock_hash mismatch")
    if not freeze or not u.get("protocol_sha256") or u.get("protocol_sha256") != freeze.get("protocol_sha256"):
        p.append("protocol_sha256 missing or not equal to the freeze record")
    return p


class OutcomeGuard:
    def __init__(self, lock: dict, unlock_file: str | Path | None = None, freeze_file: str | Path | None = None):
        verify_lock(lock)                     # recomputed hash + structure, always
        self.lock = lock
        self.roles = {pid: r for r, ps in lock["pids_by_role"].items() for pid in ps}
        self.test_products = set(lock["products"]["test_products"])
        self.unlocked = False
        self.unlock_problems: list[str] = ["no unlock record"]
        if unlock_file and Path(unlock_file).exists():
            fr = json.loads(Path(freeze_file).read_text()) if freeze_file and Path(freeze_file).exists() else None
            self.unlock_problems = unlock_problems(lock, json.loads(Path(unlock_file).read_text()), fr)
            self.unlocked = not self.unlock_problems

    def outcomes(self, long: pd.DataFrame, roles: set[str], items: set[int] | None = None) -> pd.DataFrame:
        items = set(items) if items is not None else set(long["item"].unique())
        if (roles & TEST_ROLES or items & self.test_products) and not self.unlocked:
            raise LockedOutcomeError(f"locked: roles={sorted(roles & TEST_ROLES)} test items="
                                     f"{sorted(items & self.test_products)} ({'; '.join(self.unlock_problems)})")
        r = long["pid"].map(self.roles)
        return long[r.isin(roles) & long["item"].isin(items)].copy()

    def counts_only(self, long: pd.DataFrame) -> pd.DataFrame:
        d = long.assign(role=long["pid"].map(self.roles), valid=long["y"].notna())
        return d.pivot_table(index="item", columns="role", values="valid", aggfunc="sum", fill_value=0)


# ---------------------------------------------------------------------------------------------
# Real-LLM pilot gate (dev only). A plain approval record, not a signature. Required before any
# real-model call; it does NOT unlock test outcomes (that is UNLOCK_TEST.json).


KNOWN_GPUS = ("L4", "A100")              # approvable: bf16-capable and fit Qwen3-8B bf16 (runbook §2)
APPROVED_MODEL_ID = "Qwen/Qwen3-8B"
APPROVED_DTYPE = "bfloat16"
PINNED_DATA_REPO = "LLM-Digital-Twin/Twin-2K-500"
PINNED_DATA_REVISION = "f883165a3026fde855dfd448e0cd16443ab257b6"
_HEX40, _HEX64 = re.compile(r"^[0-9a-f]{40}$"), re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def gpu_model(nvidia_smi: str | None) -> str | None:
    """Exact GPU model token from `nvidia-smi --query-gpu=name,...` output, e.g. 'NVIDIA L4, 23034 MiB' -> 'L4',
    'NVIDIA L40S' -> 'L40S', 'NVIDIA A100-SXM4-40GB' -> 'A100'. None if absent, unparsable or mixed GPUs."""
    if not nvidia_smi or not str(nvidia_smi).strip():
        return None
    models = set()
    for line in str(nvidia_smi).strip().splitlines():
        name = line.split(",")[0].strip()
        toks = [t for t in re.split(r"\s+", name) if t.upper() not in ("NVIDIA", "TESLA", "GEFORCE")]
        if not toks:
            return None
        models.add(toks[0].split("-")[0].upper())
    return models.pop() if len(models) == 1 else None


def _text(rec: dict, f: str) -> str | None:
    v = rec.get(f)
    if not isinstance(v, str):
        return None
    v = v.strip()
    return None if (not v or v.lower() in ("none", "null", "pending", "tbd") or v.startswith("<")) else v


def pilot_approval_problems(rec: dict | None, lock: dict, status: dict) -> list[str]:
    """Problems that block the real-LLM dev pilot, checked BEFORE any model is loaded (notebook and CLI).
    `status` = prepare status of THIS run plus 'gpu' (raw nvidia-smi text) and optional 'data_mode'."""
    if not isinstance(rec, dict) or not rec:
        return ["no PILOT_APPROVAL.json"]
    p: list[str] = []
    for f in ("approved_by", "qc1_reviewer"):
        if _text(rec, f) is None:
            p.append(f"missing {f}")
    if not _DATE.match(_text(rec, "date") or ""):
        p.append("date must be YYYY-MM-DD")
    if rec.get("qc1_verdict") != "PASS":
        p.append("qc1_verdict != PASS")
    if rec.get("real_cpu_audit") != "PASS":
        p.append("real_cpu_audit != PASS (independent check of the real-data CPU audit summary)")
    if not _HEX64.match(_text(rec, "real_cpu_audit_zip_sha256") or ""):
        p.append("real_cpu_audit_zip_sha256 must be the 64-hex sha256 of the checked audit ZIP")
    missing = [d for d in PILOT_DECISIONS if (rec.get("decisions") or {}).get(d) not in PILOT_OK]
    if missing:
        p.append(f"pre-pilot author decisions not resolved: {missing}")
    if rec.get("branch") != "B0":
        p.append("branch must be present and equal 'B0'")
    # model provenance and precision
    if rec.get("model_id") != APPROVED_MODEL_ID:
        p.append(f"model_id must be {APPROVED_MODEL_ID}")
    if not _HEX40.match(_text(rec, "model_revision") or ""):
        p.append("model_revision must be a 40-hex model commit")
    if rec.get("dtype") != APPROVED_DTYPE:
        p.append(f"dtype must be {APPROVED_DTYPE}")
    # hardware: exact model token, approvable list only
    gpu = _text(rec, "gpu")
    if gpu not in KNOWN_GPUS:
        p.append(f"gpu must be one of {KNOWN_GPUS} (got {rec.get('gpu')!r})")
    runtime = gpu_model(status.get("gpu"))
    if runtime is None:
        p.append("runtime GPU not detected or not a single model")
    elif gpu is not None and runtime != gpu.upper():
        p.append(f"runtime GPU {runtime!r} is not the approved {gpu!r}")
    # bound to the verified lock and the pinned data revision
    try:
        verify_lock(lock)
    except Exception as e:                                  # noqa: BLE001
        p.append(f"lock invalid: {e}")
    if not _HEX64.match(_text(rec, "lock_hash") or "") or rec.get("lock_hash") != lock.get("lock_hash"):
        p.append("lock_hash missing or not equal to the verified lock")
    prov = status.get("data_provenance") or {}
    if rec.get("data_revision") != PINNED_DATA_REVISION:
        p.append("data_revision must be the pinned revision")
    if (prov.get("repo_id") != PINNED_DATA_REPO or prov.get("revision") != PINNED_DATA_REVISION
            or prov.get("resolved_sha") != PINNED_DATA_REVISION
            or (lock.get("meta") or {}).get("revision") != PINNED_DATA_REVISION):
        p.append("data not verified as the pinned Hub revision (fixture/upload/unknown data are refused)")
    if "data_mode" in status and status.get("data_mode") != "hub":
        p.append(f"data_mode must be 'hub' (got {status.get('data_mode')!r})")
    # this run's state
    if status.get("gate_open") is not True:
        p.append("linkage gate closed in this run")
    if (status.get("profile_decoding") or {}).get("all_ok") is not True:
        p.append("profile decoding not verified in this run")
    if status.get("test_unlocked") is not False:
        p.append("test must be locked for the dev pilot")
    return p


def pilot_runtime_problems(rec: dict, backend) -> list[str]:
    """After loading, BEFORE any generation: the loaded model must be the approved commit and precision."""
    p = []
    if getattr(backend, "is_mock", True):
        p.append("backend is a mock")
    if getattr(backend, "model_id", None) != rec.get("model_id"):
        p.append("loaded model_id differs from approval")
    if getattr(backend, "revision", None) != rec.get("model_revision"):
        p.append("requested model revision differs from approval")
    if getattr(backend, "resolved_revision", None) != rec.get("model_revision"):
        p.append("resolved (loaded) model revision differs from approval")
    if getattr(backend, "dtype_used", None) != rec.get("dtype") or getattr(backend, "dtype_verified", None) != rec.get("dtype"):
        p.append("loaded precision not verified as the approved dtype")
    return p


def main_dev_run_problems(rec: dict | None, lock: dict, status: dict, freeze: dict | None, protocol_path: str | Path) -> list[str]:
    """Problems that block the MAIN dev run (real LLM, dev roles and dev products only), checked before loading a model.
    MAIN_DEV_APPROVAL.json = the pilot approval fields plus engine, and one of two routes:
    (a) qc2_reviewer, qc2_verdict = PASS and a valid author protocol freeze of the current PROTOCOL.md;
    (b) qc2_verdict = DEFERRED_BY_AUTHOR with the author's own words in author_instruction, and protocol_sha256 of the
        current PROTOCOL.md. Route (b) is not a review and not a freeze: it can never help to unlock the test."""
    if not isinstance(rec, dict) or not rec:
        return ["no MAIN_DEV_APPROVAL.json"]
    p = list(pilot_approval_problems(rec, lock, status))
    deferred = rec.get("qc2_verdict") == "DEFERRED_BY_AUTHOR"
    if deferred:
        if _text(rec, "author_instruction") is None:
            p.append("qc2 deferred without the author's instruction")
    else:
        p += freeze_problems(lock, freeze)
        if _text(rec, "qc2_reviewer") is None:
            p.append("missing qc2_reviewer")
        if rec.get("qc2_verdict") != "PASS":
            p.append("qc2_verdict != PASS")
    if rec.get("engine") not in ("vllm", "hf"):
        p.append("engine must be 'vllm' or 'hf'")
    fixed = (rec if deferred else (freeze or {})).get("protocol_sha256")
    if not Path(protocol_path).exists() or fixed != sha256_file(protocol_path):
        p.append("PROTOCOL.md differs from the fixed protocol")
    return p


def main_test_run_problems(rec: dict | None, lock: dict, status: dict, freeze: dict | None,
                           protocol_path: str | Path) -> list[str]:
    """Problems that block the MAIN TEST run (PROTOCOL v1.7 §7c), checked before a model is loaded.
    MAIN_TEST_APPROVAL.json = the pilot approval fields plus engine, qc2_reviewer and qc2_verdict = PASS.
    There is no deferral route: the test stage needs QC2 = PASS, a valid author freeze of the CURRENT protocol and a
    valid UNLOCK_TEST.json (status['test_unlocked'] is True only when the guard accepted that record)."""
    if not isinstance(rec, dict) or not rec:
        return ["no MAIN_TEST_APPROVAL.json"]
    p = list(pilot_approval_problems(rec, lock, {**status, "test_unlocked": False}))   # same model/data/GPU checks
    p += freeze_problems(lock, freeze)
    if _text(rec, "qc2_reviewer") is None:
        p.append("missing qc2_reviewer")
    if rec.get("qc2_verdict") != "PASS":
        p.append("qc2_verdict != PASS (no deferral for the test stage)")
    if rec.get("engine") not in ("vllm", "hf"):
        p.append("engine must be 'vllm' or 'hf'")
    if status.get("test_unlocked") is not True:
        p.append("test stage not unlocked (UNLOCK_TEST.json missing or invalid)")
    fixed = (freeze or {}).get("protocol_sha256")
    if not Path(protocol_path).exists() or fixed != sha256_file(protocol_path):
        p.append("PROTOCOL.md differs from the frozen protocol")
    if rec.get("protocol_sha256") != fixed:
        p.append("approval protocol_sha256 differs from the freeze record")
    return p
