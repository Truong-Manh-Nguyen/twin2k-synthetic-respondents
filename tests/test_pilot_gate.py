"""Strict real-LLM pilot gate. No model is loaded in these tests."""
import copy

import pytest

from scr.guard import (DEFERRED_DECISIONS, PILOT_DECISIONS, PINNED_DATA_REPO, PINNED_DATA_REVISION,
                       freeze_decision_problems, gpu_model, pilot_approval_problems, pilot_runtime_problems)
from scr.splits import ROLES, assign_roles, choose_products, make_lock

REV40 = "a" * 40


@pytest.fixture(scope="module")
def lock():
    pids = [f"p{i:04d}" for i in range(400)]
    roles = assign_roles(pids, "salt", {"dev_frame": .15, "dev_truth": .2, "test_frame": .25, "test_truth": .4})
    return make_lock(roles, choose_products(list(range(1, 41)), "salt", 10, 10), {"revision": PINNED_DATA_REVISION})


def status(**kw):
    s = {"gate_open": True, "profile_decoding": {"all_ok": True}, "data_mode": "hub", "test_unlocked": False,
         "gpu": "NVIDIA L4, 23034 MiB",
         "data_provenance": {"repo_id": PINNED_DATA_REPO, "revision": PINNED_DATA_REVISION, "resolved_sha": PINNED_DATA_REVISION}}
    s.update(kw)
    return s


def good(lock):
    return {"approved_by": "author", "date": "2026-12-19", "qc1_reviewer": "independent", "qc1_verdict": "PASS",
            "real_cpu_audit": "PASS", "real_cpu_audit_zip_sha256": "b" * 64, "lock_hash": lock["lock_hash"],
            "data_revision": PINNED_DATA_REVISION, "model_id": "Qwen/Qwen3-8B", "model_revision": REV40,
            "dtype": "bfloat16", "branch": "B0", "gpu": "L4",
            "decisions": {d: "confirmed_provisional_subject_to_qc1" for d in PILOT_DECISIONS}}


def test_complete_record_passes(lock):
    assert pilot_approval_problems(good(lock), lock, status()) == []


def test_missing_record_blocks(lock):
    assert pilot_approval_problems(None, lock, status()) == ["no PILOT_APPROVAL.json"]


@pytest.mark.parametrize("field,value", [
    ("qc1_verdict", "REVISE"), ("real_cpu_audit", "PENDING"), ("lock_hash", "0" * 64), ("branch", "B1"),
    ("approved_by", None), ("approved_by", "None"), ("qc1_reviewer", "<name>"), ("date", "19/12/2026"),
    ("gpu", "L40S"), ("gpu", "T4"), ("gpu", None), ("model_id", "Qwen/Qwen3-14B"), ("model_revision", None),
    ("model_revision", "main"), ("dtype", "float16"), ("data_revision", "main"), ("real_cpu_audit_zip_sha256", None)])
def test_each_field_blocks(lock, field, value):
    r = good(lock); r[field] = value
    assert pilot_approval_problems(r, lock, status()), (field, value)


def test_absent_branch_blocks(lock):
    r = good(lock); r.pop("branch")
    assert any("branch" in x for x in pilot_approval_problems(r, lock, status()))


def test_gpu_exact_match_not_substring(lock):
    assert gpu_model("NVIDIA L40S, 46068 MiB") == "L40S" and gpu_model("NVIDIA L4, 23034 MiB") == "L4"
    assert gpu_model("NVIDIA A100-SXM4-40GB, 40960 MiB") == "A100" and gpu_model(None) is None
    assert gpu_model("NVIDIA L4, 1\nNVIDIA A100-SXM4-40GB, 2") is None          # mixed GPUs
    for g in ("NVIDIA L40S, 46068 MiB", "Tesla T4, 15360 MiB", None, ""):
        assert pilot_approval_problems(good(lock), lock, status(gpu=g)), g


@pytest.mark.parametrize("kw", [
    {"gate_open": False}, {"gate_open": None}, {"profile_decoding": {"all_ok": None}}, {"data_mode": "fixture"},
    {"data_mode": None}, {"data_mode": "upload"}, {"test_unlocked": True}, {"test_unlocked": None},
    {"data_provenance": {"repo_id": PINNED_DATA_REPO, "revision": "unverified-local-upload", "resolved_sha": None}},
    {"data_provenance": {}}])
def test_run_state_blocks(lock, kw):
    assert pilot_approval_problems(good(lock), lock, status(**kw)), kw


def test_lock_must_verify_and_be_pinned(lock):
    bad = copy.deepcopy(lock); bad["pids_by_role"]["dev_frame"] = bad["pids_by_role"]["dev_frame"][1:]
    assert any("lock" in x for x in pilot_approval_problems(good(lock), bad, status()))
    other = make_lock(assign_roles([f"q{i}" for i in range(300)], "s", {"dev_frame": .15, "dev_truth": .2,
                      "test_frame": .25, "test_truth": .4}), choose_products(list(range(1, 41)), "s", 10, 10),
                      {"revision": "main"})
    r = good(other)
    assert any("pinned" in x for x in pilot_approval_problems(r, other, status()))


def test_provisional_ok_for_pilot_but_not_for_freeze(lock):
    r = good(lock)
    assert pilot_approval_problems(r, lock, status()) == []
    assert freeze_decision_problems(r["decisions"])
    assert not freeze_decision_problems({d: "confirmed" for d in PILOT_DECISIONS + DEFERRED_DECISIONS})


class FakeBackend:      # attributes only; no model is loaded
    is_mock = False
    def __init__(self, **kw):
        self.model_id, self.revision, self.dtype_used, self.dtype_verified = "Qwen/Qwen3-8B", REV40, "bfloat16", "bfloat16"
        self.resolved_revision = REV40
        self.__dict__.update(kw)


def test_runtime_check_revision_and_precision(lock):
    r = good(lock)
    assert pilot_runtime_problems(r, FakeBackend()) == []
    for kw in ({"revision": "b" * 40}, {"resolved_revision": "c" * 40}, {"resolved_revision": None}, {"dtype_used": "float16"}, {"dtype_verified": None}, {"model_id": "x"}, {"is_mock": True}):
        assert pilot_runtime_problems(r, FakeBackend(**kw)), kw


def test_cli_real_pilot_blocked_without_approval(tmp_path, monkeypatch):
    """CLI applies the same gate before any model load (TransformersBackend must never be constructed)."""
    import scr.backends as B
    from scr import cli
    monkeypatch.setattr(B, "TransformersBackend", lambda *a, **k: (_ for _ in ()).throw(AssertionError("model loaded")))
    import make_fixtures
    make_fixtures.main(str(tmp_path / "d"), n=600, seed=7)
    with pytest.raises(SystemExit) as e:
        cli.main(["pilot", "--data-dir", str(tmp_path / "d"), "--backend", "hf", "--allow-real-llm",
                  "--out", str(tmp_path / "o"), "--ckpt-dir", str(tmp_path / "c")])
    assert "blocked" in str(e.value)
