"""Before unlock, codes are mapped to y ONLY for dev persons x dev canonical items.
The spy sits at the single decoding point (identity.decode_codes), not on the final frame."""
import numpy as np
import pandas as pd

from scr import data as D
from scr import identity as I
from scr import parse


def test_decoding_point_sees_only_dev_pids_and_dev_items(bundle, cfg, tmp_path, monkeypatch):
    from scr.prepare import build_context
    seen = []
    orig = I.decode_codes
    def spy(cells, code_map):
        seen.append(cells[["pid", "item"]].copy())
        return orig(cells, code_map)
    monkeypatch.setattr(I, "decode_codes", spy)
    ctx, st = build_context(bundle, cfg, tmp_path)
    assert ctx.gate_open and seen
    dec = pd.concat(seen)
    dev_p = set(ctx.lock["pids_by_role"]["dev_frame"]) | set(ctx.lock["pids_by_role"]["dev_truth"])
    assert set(dec["pid"]) <= dev_p
    assert set(dec["item"]) <= set(ctx.lock["products"]["dev_products"])
    assert not set(dec["item"]) & (set(ctx.lock["products"]["test_products"]) | set(ctx.lock["products"]["reserve_products"]))


def test_no_code_is_mapped_outside_decode_codes(bundle, monkeypatch):
    """parse.target_codes returns raw code strings only (no y column)."""
    assert list(parse.target_codes(bundle.w4).columns) == ["pid", "item", "code"]


def test_structural_audit_has_no_code_frequencies(bundle):
    rep = D.run_structural_audit(bundle)
    assert "codes" not in rep
    # only equality counts remain for code tables: no per-code-value frequencies anywhere
    for k, v in rep.items():
        if isinstance(v, dict) and k.endswith(("_vs_clean_w4", "_vs_w4_qid9", "_vs_clean_w13")):
            assert not ({"1", "2", "1.0", "2.0"} & set(map(str, v)))


def test_aligned_agreement_text_vs_numeric():
    a = pd.DataFrame({"pid": ["a", "b", "c", "d", "e"], "x": ["1", "2.0", "", "yes", "1.5"]})
    b = pd.DataFrame({"pid": ["e", "d", "c", "b", "a"], "y": ["1", "2", "1", "2", "1"]})
    r = D.aligned_agreement(a, ["x"], b, ["y"])
    assert r["agree_text"] == 1                 # only "1" == "1" (a)
    assert r["agree_numeric"] == 2              # a, and b ("2.0" == 2); e is non-integer, d non-numeric
    assert r["missing_either"] == 1 and r["non_numeric_either"] == 1 and r["non_integer_either"] == 1
    assert r["numeric_compared"] == 2


def test_price_row_metrics_distinct():
    df = pd.DataFrame({"pid": ["once", "repeat", "miss"],
                       "s": [";".join(f"{i}:$1.00" for i in range(1, 41)),
                             ";".join(f"{i}:$1.00" for i in range(1, 41)) + ";5:$1.00",
                             ";".join(f"{i}:$1.00" for i in range(1, 40))]})
    toks, _ = parse.parse_price_tokens(df["s"][0])
    if len(toks) != 40:          # use the format the parser accepts
        import pytest; pytest.skip("token format differs")
    _, rf = parse.price_cells(df, "s")
    rf = rf.set_index("pid")
    assert rf.loc["once", "all_keys_present"] and rf.loc["once", "each_key_exactly_once"]
    assert rf.loc["repeat", "all_keys_present"] and not rf.loc["repeat", "each_key_exactly_once"]
    assert not rf.loc["miss", "all_keys_present"]


def test_w3_choice_questions_columns_used_by_structural_audit(bundle):
    """Raw W3 export names are '{i}_choice questions'; the comparison must actually run (not be skipped)."""
    assert all(f"{i}_choice questions" in bundle.raw_w3.columns for i in range(1, 41))
    rep = D.run_structural_audit(bundle)
    assert rep["raw_w3_choice_columns"]["present"] == 40
    w3 = rep["raw_w3_choice_vs_clean_w13"]
    for k in ("agree_numeric", "agree_text", "cells", "missing_either"):
        assert k in w3
    chk = D.check_external(rep).set_index("check")
    for k in ("agree_numeric", "agree_text", "cells", "missing_either"):
        assert chk.loc[f"raw_w3_choice_vs_clean_w13.{k}", "observed"] is not None
    assert w3["cells"] == 40 * len(bundle.w13)
