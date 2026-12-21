"""Every edit to a lock is caught by the recomputed hash or the data/config check;
the protocol freeze never rewrites the lock; nothing decodes test answers before unlock. SYNTHETIC."""
import json
import shutil

import pandas as pd
import pytest
from scr.guard import DEFERRED_DECISIONS, PILOT_DECISIONS
FINAL_DECISIONS = {d: "confirmed" for d in PILOT_DECISIONS + DEFERRED_DECISIONS}

from scr.splits import (LockError, ROLES, assign_roles, compute_lock_hash, lock_problems, make_lock,
                        sample_pids, verify_lock)
from scr.utils import stable_hash

FR = {"dev_frame": .15, "dev_truth": .2, "test_frame": .25, "test_truth": .4}
PIDS = [str(i) for i in range(400)]
META = {"schema": "v3-canonical-a4", "revision": "rev1", "data_sha256": "d1", "salt": "s", "fractions": FR,
        "min_valid_per_role": 20, "n_dev_products": 2, "n_test_products": 2}
EXP = dict(META, pids=PIDS)


def _lock():
    return make_lock(assign_roles(PIDS, "s", FR), {"dev_products": [1, 2], "test_products": [3, 4],
                                                   "reserve_products": [5]}, dict(META))


def _rehash(lk):
    lk["lock_hash"] = compute_lock_hash(lk)
    return lk


def test_valid_lock_passes_and_hash_ignores_only_timestamp():
    a = _lock()
    assert lock_problems(a, EXP) == []
    b = json.loads(json.dumps(a)); b["created_utc"] = "1999-01-01T00:00:00+00:00"
    assert compute_lock_hash(b) == a["lock_hash"]


@pytest.mark.parametrize("edit", [
    lambda lk: lk["products"]["dev_products"].__setitem__(0, 6),          # change a product, no overlap
    lambda lk: lk["products"]["reserve_products"].append(7),
    lambda lk: lk["meta"].__setitem__("revision", "rev2"),
    lambda lk: lk["meta"].__setitem__("salt", "other"),
    lambda lk: lk.__setitem__("schema", "v2-canonical-a4"),
    lambda lk: lk["meta"].__setitem__("joint_complete_counts", {"dev_frame": 999}),
])
def test_any_edit_without_rehash_is_caught(edit):
    lk = _lock()
    edit(lk)
    with pytest.raises(LockError, match="recomputed"):
        verify_lock(lk)


@pytest.mark.parametrize("edit,msg", [
    (lambda lk: lk["meta"].__setitem__("revision", "rev2"), "revision"),
    (lambda lk: lk["meta"].__setitem__("salt", "other"), "salt"),
    (lambda lk: lk["meta"].__setitem__("data_sha256", "d2"), "data_sha256"),
    (lambda lk: lk.__setitem__("schema", "v2-canonical-a4"), "schema"),
    (lambda lk: lk["meta"].__setitem__("fractions", {**FR, "dev_frame": .2, "test_truth": .35}), "fractions"),
    (lambda lk: lk["products"].__setitem__("dev_products", [1]), "dev products"),
])
def test_rehashed_edits_caught_by_expected_data_and_config(edit, msg):
    lk = _lock()
    edit(lk)
    _rehash(lk)
    assert any(msg in p for p in lock_problems(lk, EXP))


def test_structural_attacks_even_when_rehashed():
    lk = _lock(); lk["pids_by_role"]["dev_frame"].append(lk["pids_by_role"]["dev_frame"][0]); _rehash(lk)
    assert any("duplicate pid" in p for p in lock_problems(lk))
    lk = _lock(); del lk["pids_by_role"]["test_truth"]; _rehash(lk)
    assert any("roles" in p for p in lock_problems(lk))
    lk = _lock(); lk["products"]["test_products"] = [2, 3]; _rehash(lk)
    assert any("overlap" in p for p in lock_problems(lk))
    lk = _lock(); lk["products"]["test_products"] = [3, 41]; _rehash(lk)
    assert any("1..40" in p for p in lock_problems(lk))
    lk = _lock(); lk["products"]["dev_products"] = [1, 1]; _rehash(lk)
    assert any("duplicate item" in p for p in lock_problems(lk))


def test_moved_pid_between_roles_caught_even_with_consistent_hashes():
    lk = _lock()
    pid = lk["pids_by_role"]["test_truth"].pop()
    lk["pids_by_role"]["dev_frame"].append(pid)
    for r in ROLES:
        lk["pids_by_role"][r].sort()
        lk["role_sizes"][r] = len(lk["pids_by_role"][r])
        lk["role_hashes"][r] = stable_hash(lk["pids_by_role"][r])
    _rehash(lk)
    assert lock_problems(lk) == []                           # self-consistent forgery ...
    assert any("reproducible" in p for p in lock_problems(lk, EXP))   # ... caught against (salt, pid)
    assert any("universe" in p for p in lock_problems(lk, dict(EXP, pids=PIDS[:-1])))


def test_old_hash_scheme_rejected():
    lk = _lock()
    lk["lock_hash"] = stable_hash({k: v for k, v in lk.items() if k not in ("created_utc", "lock_hash", "schema")})
    with pytest.raises(LockError):
        verify_lock(lk)


def test_protocol_freeze_keeps_lock_and_samples(tmp_path, bundle, cfg):
    """null -> frozen: the lock file is byte-identical, the context reloads it, samples are unchanged."""
    from scr.guard import freeze_protocol
    from scr.pipeline import complete_frame
    from scr.prepare import build_context
    d = tmp_path / "d"
    ctx1, st1 = build_context(bundle, cfg, d)
    raw = (d / "split_lock.json").read_bytes()
    proto = tmp_path / "PROTOCOL.md"
    proto.write_text("frozen\n")
    fr = freeze_protocol(ctx1.lock, proto, d / "protocol_freeze.json", "author", "2027-01-01", decisions=FINAL_DECISIONS)
    ctx2, st2 = build_context(bundle, dict(cfg, protocol_sha256=fr["protocol_sha256"]), d)
    assert (d / "split_lock.json").read_bytes() == raw and st2["lock"].startswith("loaded")
    items = ctx1.lock["products"]["dev_products"]
    assert complete_frame(ctx1, "dev_frame", items) == complete_frame(ctx2, "dev_frame", items)
    f = complete_frame(ctx1, "dev_frame", items)
    assert sample_pids(f, 5, 7) == sample_pids(complete_frame(ctx2, "dev_frame", items), 5, 7)
    with pytest.raises(ValueError):
        build_context(bundle, dict(cfg, protocol_sha256="different"), d)
    with pytest.raises(RuntimeError):
        freeze_protocol(ctx1.lock, proto, d / "protocol_freeze.json", "someone else", "2027-02-02", decisions=FINAL_DECISIONS)


def test_existing_lock_never_rewritten_on_mismatch(tmp_path, bundle, cfg):
    from scr.prepare import build_context
    d = tmp_path / "d"
    build_context(bundle, cfg, d)
    raw = (d / "split_lock.json").read_bytes()
    for bad in (dict(cfg, split_salt="other"), dict(cfg, n_dev_products=9), dict(cfg, min_valid_per_role=21)):
        with pytest.raises(LockError):
            build_context(bundle, bad, d)
        assert (d / "split_lock.json").read_bytes() == raw
    lk = json.loads(raw); lk["products"]["reserve_products"] = lk["products"]["reserve_products"][1:]
    (d / "split_lock.json").write_text(json.dumps(lk))
    with pytest.raises(LockError):
        build_context(bundle, cfg, d)


def test_prepare_decodes_no_test_answers_before_unlock(ctx):
    test_pids = set(ctx.lock["pids_by_role"]["test_frame"]) | set(ctx.lock["pids_by_role"]["test_truth"])
    assert not set(ctx.y_long["pid"]) & test_pids
    assert set(ctx.y_long["item"]) <= set(ctx.lock["products"]["dev_products"])
    assert not ctx.guard.unlocked
