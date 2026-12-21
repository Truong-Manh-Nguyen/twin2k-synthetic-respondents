import json

import pandas as pd
import pytest
from scr.guard import DEFERRED_DECISIONS, PILOT_DECISIONS
FINAL_DECISIONS = {d: "confirmed" for d in PILOT_DECISIONS + DEFERRED_DECISIONS}

from scr import parse
from scr.guard import LockedOutcomeError, OutcomeGuard
from scr.profiles import (DEFAULT_ALLOWLIST, LeakageError, build_profiles, check_allowlist, profile_to_text,
                          check_no_product_names)
from scr.splits import ROLES, assign_roles, make_lock, sample_pids, verify_lock, write_lock

FR = {"dev_frame": .15, "dev_truth": .2, "test_frame": .25, "test_truth": .4}


def test_repeated_purchase_items_denied():
    for bad in ["QID9_1", "QID9_40", "3_Q295", "12_choice", "1_choice questions", "12_Choice Questions",
                " qid9_3 ", "QID9_7_TEXT", "Rand Dollars String", "randdollarsstring_test", "price_level",
                "persona_summary", "wave4_purchase", "BUY_intent", "1 _Q295"]:
        with pytest.raises(LeakageError):
            check_allowlist({bad: "x"})


def test_profiles_exclude_w13_purchase_items(bundle):
    assert all(c in bundle.w13.columns for c in parse.TARGET_COLS)   # W3 repeat present in file
    prof, schema, rep = build_profiles(bundle.w13, DEFAULT_ALLOWLIST, bundle.catalog, None,
                                       bundle.raw_w1_labels, bundle.raw_w1_importids)
    assert rep["all_ok"] and rep["n_fields_ok"] == 14
    assert not any(c.startswith("QID9") for c in prof.columns)
    assert set(prof.columns) == set(DEFAULT_ALLOWLIST.values())
    assert prof.iloc[0]["sex"] in ("Male", "Female")              # decoded via catalogue options (csv_columns)
    assert all(schema.options[c] for c in prof.columns)


def test_forbidden_fields_do_not_change_profile_prompt_or_seed(bundle):
    """Perturb ONLY forbidden fields (W3 purchase answers, extra non-allowlisted columns);
    profiles, prompt text and profile keys must be byte-identical."""
    from scr import prompts as P
    from scr.profiles import profile_key
    w = bundle.w13.copy()
    for c in parse.TARGET_COLS:
        w[c] = w[c].map(lambda v: "1" if v == "2" else "2")
    for c in [c for c in w.columns if c.startswith("QID2") and c not in DEFAULT_ALLOWLIST]:
        w[c] = "9"
    lab = (bundle.raw_w1_labels, bundle.raw_w1_importids)
    a, _, ra = build_profiles(bundle.w13, DEFAULT_ALLOWLIST, bundle.catalog, None, *lab)
    b, _, rb = build_profiles(w, DEFAULT_ALLOWLIST, bundle.catalog, None, *lab)
    assert ra == rb
    pd.testing.assert_frame_equal(a, b)
    for pid in a.index[:20]:
        ta, tb = profile_to_text(a.loc[pid].to_dict()), profile_to_text(b.loc[pid].to_dict())
        assert ta == tb
        assert P.decision_messages(ta, "Soup", "X soup", 199) == P.decision_messages(tb, "Soup", "X soup", 199)
        assert profile_key(a.loc[pid].to_dict()) == profile_key(b.loc[pid].to_dict())

def test_profile_text_guard():
    with pytest.raises(LeakageError):
        profile_to_text({"note": "The product is priced at: $3"})
    assert "income" in profile_to_text({"family_income": "$30,000-$50,000"})
    with pytest.raises(LeakageError):
        check_no_product_names("likes Bud Light Beer", ["Bud Light Beer"])


def test_split_disjoint_deterministic_order_free():
    pids = [str(i) for i in range(1000)]
    a = assign_roles(pids, "s", FR)
    b = assign_roles(list(reversed(pids)), "s", FR)
    assert a.equals(b)
    assert set(a.unique()) == set(ROLES)
    c = assign_roles(pids, "other-salt", FR)
    assert not a.equals(c)


def test_lock_verify_and_no_overwrite(tmp_path):
    pids = [str(i) for i in range(200)]
    roles = assign_roles(pids, "s", FR)
    lock = make_lock(roles, {"dev_products": [1, 2], "test_products": [3, 4], "reserve_products": []}, {})
    verify_lock(lock)
    write_lock(lock, tmp_path / "l.json")
    lock2 = make_lock(assign_roles(pids, "s2", FR), lock["products"], {})
    with pytest.raises(RuntimeError):
        write_lock(lock2, tmp_path / "l.json")
    bad = json.loads(json.dumps(lock))
    bad["pids_by_role"]["test_truth"].append(bad["pids_by_role"]["dev_frame"][0])
    with pytest.raises(AssertionError):
        verify_lock(bad)


def _lock_and_unlock(tmp_path):
    from scr.guard import freeze_protocol
    pids = [str(i) for i in range(200)]
    lock = make_lock(assign_roles(pids, "s", FR), {"dev_products": [1], "test_products": [2], "reserve_products": []}, {})
    proto = tmp_path / "PROTOCOL.md"
    proto.write_text("frozen protocol text\n")
    fr_path = tmp_path / "protocol_freeze.json"
    fr = freeze_protocol(lock, proto, fr_path, "author", "2027-01-01", decisions=FINAL_DECISIONS)
    good = {"approved_by": "author", "date": "2027-01-02", "qc1_verdict": "PASS", "qc2_verdict": "PASS",
            "lock_hash": lock["lock_hash"], "protocol_sha256": fr["protocol_sha256"]}
    return pids, lock, fr_path, good


def test_guard_blocks_test_outcomes(tmp_path):
    pids, lock, fr_path, good = _lock_and_unlock(tmp_path)
    long = pd.DataFrame({"pid": pids * 2, "item": [1] * 200 + [2] * 200, "y": [1.0] * 400})
    g = OutcomeGuard(lock)
    assert len(g.outcomes(long, {"dev_frame"}, {1})) > 0
    with pytest.raises(LockedOutcomeError):
        g.outcomes(long, {"test_truth"}, {1})
    with pytest.raises(LockedOutcomeError):
        g.outcomes(long, {"dev_frame"}, {2})
    u = tmp_path / "unlock.json"
    u.write_text(json.dumps(good))
    assert not OutcomeGuard(lock, u).unlocked                   # no freeze record -> impossible
    assert OutcomeGuard(lock, u, fr_path).unlocked
    for k, v in [("approved_by", " "), ("date", ""), ("qc1_verdict", "REVISE"), ("qc2_verdict", None),
                 ("lock_hash", "x"), ("protocol_sha256", "zzz"), ("protocol_sha256", "")]:
        u.write_text(json.dumps({**good, k: v}))
        g2 = OutcomeGuard(lock, u, fr_path)
        assert not g2.unlocked and g2.unlock_problems
    u.write_text(json.dumps(good))
    fr = json.loads(fr_path.read_text()); fr["protocol_sha256"] = "edited"
    fr_path.write_text(json.dumps(fr))
    assert not OutcomeGuard(lock, u, fr_path).unlocked          # edited freeze record
    cnt = g.counts_only(long)       # outcome-free counts are always allowed
    assert cnt.values.sum() == 400


def test_sampling_seed_reproducible():
    from scr.utils import derive_seed
    assert derive_seed("a", 1) == derive_seed("a", 1) != derive_seed("a", 2)
    assert derive_seed("sample", "dev", 5, 0) == 116845605   # regression: seeds must not change silently
    f = [str(i) for i in range(100)]
    assert sample_pids(f, 10, 42) == sample_pids(list(reversed(f)), 10, 42)


def test_context_dev_test_products_disjoint(ctx):
    p = ctx.lock["products"]
    assert not set(p["dev_products"]) & set(p["test_products"])
    sizes = ctx.lock["role_sizes"]
    assert sum(sizes.values()) == 320
    assert ctx.lock["schema"] == ctx.lock["meta"]["schema"] == "v3-canonical-a4"


def test_obsolete_lock_renamed_without_reading_pids(tmp_path):
    from scr.prepare import LegacyLockError, invalidate_obsolete_lock
    p = tmp_path / "split_lock.json"
    p.write_text('{"meta": {"schema": "v1"}, "pids_by_role": ' + '"' + "x" * 10000 + '"}')
    dst = invalidate_obsolete_lock(p)
    assert dst and not p.exists() and "obsolete" in dst
    p.write_text('{"meta": {"schema": "v3-canonical-a4"}}')
    assert invalidate_obsolete_lock(p) is None and p.exists()
    p.write_text('{"meta": {"schema": "v2-canonical-a4"}}')          # older CANONICAL lock: never touched
    before = p.read_bytes()
    with pytest.raises(LegacyLockError):
        invalidate_obsolete_lock(p)
    assert p.read_bytes() == before
