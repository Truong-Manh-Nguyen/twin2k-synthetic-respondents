"""Demographic decoding against independent labels; linkage accounting. SYNTHETIC."""
import json
from dataclasses import replace

import pandas as pd
import pytest

from scr.profiles import options_from_catalog, verify_field_decoding

OPTS = ["Less than $30,000", "$30,000-$50,000", "$50,000-$75,000"]
IDX = [f"p{i}" for i in range(9)]


def _codes(vals):
    return pd.Series(vals, index=IDX[:len(vals)])


def test_non_consecutive_codes_mapped_by_labels_not_position():
    codes = _codes(["4", "7", "9", "4", "7", "9"])
    labels = _codes([OPTS[2], OPTS[0], OPTS[1], OPTS[2], OPTS[0], OPTS[1]])
    m, rep = verify_field_decoding(codes, labels, OPTS)
    assert rep["verdict"] == "OK" and m == {"4": OPTS[2], "7": OPTS[0], "9": OPTS[1]}
    assert not rep["codes_consecutive_1_to_k"]


def test_positional_guess_is_never_used():
    codes = _codes(["1", "2", "3"])
    labels = _codes([OPTS[2], OPTS[1], OPTS[0]])            # reversed: position guess would be wrong
    m, rep = verify_field_decoding(codes, labels, OPTS)
    assert m == {"1": OPTS[2], "2": OPTS[1], "3": OPTS[0]}
    m, rep = verify_field_decoding(codes, None, OPTS)       # no independent labels -> blocked, no guess
    assert rep["verdict"] == "BLOCKED" and m == {}


@pytest.mark.parametrize("codes,labels,why", [
    (["1", "1", "2"], [OPTS[0], OPTS[1], OPTS[1]], "ambiguous"),        # code 1 carries two labels
    (["1", "2", "3"], [OPTS[0], OPTS[0], OPTS[1]], "one label"),        # two codes -> one label
    (["1", "2", "3"], [OPTS[0], OPTS[1], "Prefer not to say"], "n_label_not_in_options"),
    (["1", "", "2"], [OPTS[0], OPTS[1], OPTS[1]], "n_label_present_code_missing"),
    (["1", "2", "2"], [OPTS[0], "", OPTS[1]], "n_code_present_label_missing"),
])
def test_ambiguous_or_inconsistent_codes_blocked(codes, labels, why):
    m, rep = verify_field_decoding(_codes(codes), _codes(labels), OPTS)
    assert rep["verdict"] == "BLOCKED" and why in rep["reason"]


def test_missing_both_sides_is_missing_not_error_and_numeric_labels():
    opts = ["1", "2", "3", "4", "More than 4"]
    m, rep = verify_field_decoding(_codes(["1", "", "5"]), _codes(["1", "", "More than 4"]), opts)
    assert rep["verdict"] == "OK" and rep["n_code_missing"] == 1 and rep["labels_numeric_text"]
    assert m == {"1": "1", "5": "More than 4"}


def test_report_has_counts_not_person_values():
    m, rep = verify_field_decoding(_codes(["1", "2"]), _codes([OPTS[0], OPTS[1]]), OPTS)
    assert not any(p in json.dumps(rep) for p in IDX)


def test_catalogue_source_must_be_unique():
    e = {"QuestionID": "QID12", "csv_columns": ["QID12"], "Options": ["Male", "Female"], "source": "wave1_3_persona_json"}
    assert options_from_catalog([e], "QID12")[0] == ["Male", "Female"]
    assert options_from_catalog([e, dict(e, source="other")], "QID12")[0] == ["Male", "Female"]
    assert options_from_catalog([e, dict(e)], "QID12")[0] is None
    assert options_from_catalog([dict(e, csv_columns=["X"])], "QID12")[0] is None
    assert options_from_catalog([dict(e, Options=["A", "a "])], "QID12")[0] is None


def test_llm_refused_when_decoding_unverified(ctx, tmp_path):
    from scr.backends import MockBackend
    from scr.pipeline import ProfilesUnverifiedError, RunConfig, run_llm
    rc = RunConfig(items=tuple(ctx.lock["products"]["dev_products"][:1]), ns=(3,), reps=1, K=2, ckpt_dir=str(tmp_path))
    with pytest.raises(ProfilesUnverifiedError):
        run_llm(replace(ctx, profiles_verified=False), rc, MockBackend(), "mock")


def test_checkpoints_hold_no_model_text_and_no_real_copies(ctx, tmp_path):
    from scr.backends import MockBackend
    from scr.pipeline import RunConfig, run_llm
    rc = RunConfig(items=tuple(ctx.lock["products"]["dev_products"][:2]), ns=(3,), reps=2, K=6, ckpt_dir=str(tmp_path))
    run_llm(ctx, rc, MockBackend(invalid_rate=0.5), "mock")
    for f in tmp_path.rglob("*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            assert all(isinstance(x, dict) and set(x) == {"status", "chars", "sha256_12"} for x in r.get("failed_raw", []))
            if r.get("status") == "copy_of_real":
                assert r["value"] is None


# ---------------------------------------------------------------- Q3 linkage accounting
def _blocks_bundle(bundle, mutate):
    """Copy of the bundle with rendered SelectedText / clean codes mutated for some dev cells."""
    import copy
    b = copy.copy(bundle)
    b.w4 = bundle.w4.copy()
    b.w4_blocks = dict(bundle.w4_blocks)
    mutate(b)
    return b


def _dev(ctx):
    return (set(ctx.lock["pids_by_role"]["dev_frame"]) | set(ctx.lock["pids_by_role"]["dev_truth"]),
            set(ctx.lock["products"]["dev_products"]))


def _cells(bundle):
    from scr.identity import build_canonical_map
    return build_canonical_map({p: bundle.w4_blocks[p] for p in bundle.w4["pid"]})[0]


def _set_label(b, pid, k, text):
    blk = json.loads(b.w4_blocks[pid])
    for q in blk[0]["Questions"]:
        if q["QuestionID"] == f"QID9_{k}":
            q["Answers"]["SelectedText"] = text
    b.w4_blocks[pid] = json.dumps(blk)


def _dev_cells(ctx, bundle, n):
    dp, di = _dev(ctx)
    c = _cells(bundle)
    c = c[c.pid.isin(dp) & c.a4_row.isin(di)]
    w = bundle.w4.set_index("pid")
    c = c[[w.at[p, f"QID9_{k}"] != "" for p, k in zip(c.pid, c.k)]]
    return list(zip(c.pid, c.k))[:n]


def test_linkage_verified_and_fully_accounted(ctx, bundle):
    from scr.prepare import verify_linkage_dev
    dp, di = _dev(ctx)
    r = verify_linkage_dev(bundle, _cells(bundle), dp, di)
    assert r["verified"] and r["n_expected"] == r["compared"] + r["both_missing"] + r["label_only"] + r["code_only"] + r["label_unmapped"]
    assert r["coverage"] == 1.0 and min(r["class_counts_label"].values()) >= 20


@pytest.mark.parametrize("kind", ["label_unmapped", "label_only", "code_only", "flip", "third_code"])
def test_linkage_refuses_each_failure_type(ctx, bundle, kind):
    from scr.prepare import verify_linkage_dev
    dp, di = _dev(ctx)
    target = _dev_cells(ctx, bundle, 3)

    def mutate(b):
        for pid, k in target:
            i = b.w4.index[b.w4.pid == pid][0]
            if kind == "label_unmapped":
                _set_label(b, pid, k, "Maybe")
            elif kind == "code_only":
                _set_label(b, pid, k, None)
            elif kind == "label_only":
                b.w4.at[i, f"QID9_{k}"] = ""
            elif kind == "flip":
                b.w4.at[i, f"QID9_{k}"] = "2" if b.w4.at[i, f"QID9_{k}"] == "1" else "1"
            elif kind == "third_code":
                b.w4.at[i, f"QID9_{k}"] = "7"
    b = _blocks_bundle(bundle, mutate)
    r = verify_linkage_dev(b, _cells(b), dp, di)
    assert not r["verified"] and r["reasons"]


def test_linkage_refuses_insufficient_evidence(ctx, bundle):
    from scr.prepare import verify_linkage_dev
    dp, di = _dev(ctx)
    r = verify_linkage_dev(bundle, _cells(bundle), set(list(dp)[:3]), di)
    assert not r["verified"] and any("min_cells" in x for x in r["reasons"])
    def blank(b):                                  # all labels and codes missing = no evidence at all
        for pid in dp:
            if pid in b.w4_blocks:
                for k in range(1, 41):
                    _set_label(b, pid, k, None)
        b.w4.loc[b.w4.pid.isin(dp), [f"QID9_{k}" for k in range(1, 41)]] = ""
    b = _blocks_bundle(bundle, blank)
    r = verify_linkage_dev(b, _cells(b), dp, di)
    assert not r["verified"] and r["compared"] == 0 and r["both_missing"] == r["n_expected"]


def test_linkage_only_looks_at_dev_cells(ctx, bundle):
    """Corrupting TEST pids or TEST items does not change the dev verdict (it is never read)."""
    from scr.prepare import verify_linkage_dev
    dp, di = _dev(ctx)
    tp = set(ctx.lock["pids_by_role"]["test_truth"])
    def mutate(b):
        b.w4.loc[b.w4.pid.isin(tp), [f"QID9_{k}" for k in range(1, 41)]] = "9"
    b = _blocks_bundle(bundle, mutate)
    r0 = verify_linkage_dev(bundle, _cells(bundle), dp, di)
    r1 = verify_linkage_dev(b, _cells(b), dp, di)
    assert r1 == r0 and r1["verified"]


# ---------------------------------------------------------------- W1 raw label column selection
def test_w1_labels_read_from_Q11_tag_not_QID11():
    from scr.profiles import raw_label_series
    raw = pd.DataFrame({"pid": ["1", "2"], "Q12": ["Male", "Female"], "QID12": ["WRONG", "WRONG"]})
    s, how = raw_label_series(raw, None, "QID12")
    assert s.tolist() == ["Male", "Female"] and "'Q12'" in how
    s, how = raw_label_series(raw, {"Q12": "QID12"}, "QID12")
    assert s is not None and "confirmed" in how
    s, how = raw_label_series(raw, {"Q12": "QID99"}, "QID12")          # ImportId contradicts the tag
    assert s is None
    s, how = raw_label_series(raw.drop(columns=["Q12"]).rename(columns={"QID12": "D7"}), {"D7": "QID12"}, "QID12")
    assert s.tolist() == ["WRONG", "WRONG"] and "ImportId" in how           # tag absent: unique ImportId match
    assert raw_label_series(raw.drop(columns=["Q12"]), None, "QID12")[0] is None
    assert raw_label_series(pd.concat([raw, raw]), None, "QID12")[0] is None   # duplicate TWIN_ID


def test_external_prepare_checks_report_only(ctx, cfg):
    from scr import data as D
    st = {"profile_decoding": {"n_fields_ok": 14, "fields": {f"f{i}": {"n_compared": 2058, "n_agree": 2058} for i in range(14)}},
          "linkage_dev": {"n_expected": 6790, "compared": 6790, "both_missing": 0, "label_only": 0, "code_only": 0,
                          "label_unmapped": 0, "cells_with_unmapped_code": 0, "code_map": {"1": 1.0, "2": 0.0},
                          "class_counts_label": {"yes": 2894, "no": 3896}, "disagree_label_yes_code_no": 0,
                          "disagree_label_no_code_yes": 0}}
    lock = {"role_sizes": dict(zip(["dev_frame", "dev_truth", "test_frame", "test_truth"], [297, 382, 501, 878])),
            "meta": {"eligible_items": list(range(1, 41))}, "products": {"dev_products": [3, 6, 11, 15, 16, 17, 20, 21, 26, 35]}}
    cfg = dict(cfg, min_valid_per_role=50)        # the external audit's config (test cfg uses 20)
    good = D.check_external_prepare(st, lock, cfg, D.PINNED_REVISION)
    assert good["applicable"].all() and good["pass"].all()
    bad = D.check_external_prepare({**st, "linkage_dev": {**st["linkage_dev"], "compared": 6789}}, lock, cfg, D.PINNED_REVISION)
    assert set(bad.loc[~bad["pass"], "check"]) == {"linkage.compared"}
    na = D.check_external_prepare(st, lock, dict(cfg, split_salt="x"), D.PINNED_REVISION)
    assert not na["applicable"].any() and not na["pass"].any()
    fx = D.check_external_prepare({}, ctx.lock, cfg, "unverified-local-upload")   # fixture: not applicable
    assert not fx["pass"].any()
    assert ctx.gate_open                                                   # gate came from the real check, not these
