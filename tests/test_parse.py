import numpy as np
import pandas as pd
import pytest

from scr import parse


def _df(strings):
    return pd.DataFrame({"pid": [str(i) for i in range(len(strings))], "s": strings})


def test_tokens_use_explicit_index_not_order():
    toks, bad = parse.parse_price_tokens('`"""`;3:$1.50;1:$2.00;2:$0.99')
    assert [(i, c) for _, i, c in toks] == [(3, 150), (1, 200), (2, 99)]
    cells, _ = parse.price_cells(_df(['`"""`;3:$1.50;1:$2.00;2:$0.99']), "s", n_items=3)
    assert cells.set_index("index")["cents"].to_dict() == {1: 200, 2: 99, 3: 150}


def test_conflict_and_missing_are_flagged_not_overwritten():
    s = "1:$2.00;2:$1.00;2:$1.10;1:$2.001"     # idx1 duplicates round to same cents; idx2 conflicts; idx3 missing
    cells, flags = parse.price_cells(_df([s]), "s", n_items=3)
    st = cells.set_index("index")["status"].to_dict()
    assert st == {1: "ok", 2: "conflict", 3: "missing"}
    assert cells.set_index("index").loc[2, "cents"] is None or pd.isna(cells.set_index("index").loc[2, "cents"])
    f = flags.iloc[0]
    assert bool(f.has_conflict) and bool(f.has_missing) and not bool(f.complete_distinct)


def test_duplicate_same_price_is_ok_but_not_complete_distinct():
    cells, flags = parse.price_cells(_df(["1:$1.00;1:$1.00;2:$3.00"]), "s", n_items=2)
    assert (cells["status"] == "ok").all()
    assert not bool(flags.iloc[0].complete_distinct)


def test_free_and_cents_rounding():
    assert parse.amount_to_cents("$0 (product is free)") == 0
    assert parse.amount_to_cents("free") == 0
    assert parse.amount_to_cents("$12.345") == 1234 or parse.amount_to_cents("$12.345") == 1235
    assert parse.amount_to_cents("$1,234.50") == 123450


def test_raw_qualtrics_skips_meta_rows_and_order(tmp_path):
    p = tmp_path / "raw.csv"
    p.write_text('TWIN_ID,1_Q295\nTWIN_ID,question text\n{"ImportId":"x"},{"ImportId":"y"}\n20,1\n10,2\n')
    df = parse.read_raw_qualtrics(str(p))
    assert df["pid"].tolist() == ["20", "10"] and df.attrs["n_nonnumeric_id_rows"] == 0


def test_code_map_inference_and_inconsistency():
    idx = pd.MultiIndex.from_tuples([("1", "a"), ("2", "a"), ("3", "a")])
    m = parse.infer_code_map(pd.Series(["1", "2", "1"], index=idx),
                             pd.Series([parse.YES_TEXT, parse.NO_TEXT, parse.YES_TEXT], index=idx))
    assert m == {"1": 1.0, "2": 0.0}
    with pytest.raises(ValueError):
        parse.infer_code_map(pd.Series(["1", "1"], index=idx[:2]),
                             pd.Series([parse.YES_TEXT, parse.NO_TEXT], index=idx[:2]))


def test_target_long_independent_of_row_order(bundle):
    """target_long keys by display position k; canonical items come only via identity.remap_answers."""
    w4 = bundle.w4
    a = parse.target_long(w4, {"1": 1.0, "2": 0.0})
    b = parse.target_long(w4.sample(frac=1, random_state=3).reset_index(drop=True), {"1": 1.0, "2": 0.0})
    pd.testing.assert_frame_equal(a, b)


def test_mapping_raw_w4_matches_clean_by_id(bundle):
    from scr.data import aligned_agreement
    r = aligned_agreement(bundle.raw_w4, parse.RAW_W4_COLS, bundle.w4, parse.TARGET_COLS)
    assert r["agree_text"] == r["cells"]          # fixture raw rows are reversed: alignment is by pid


def test_piped_fields_detected():
    assert parse.piped_fields("x ${lm://Field/2} y ${e://Field/price}") == ["${lm://Field/2}", "${e://Field/price}"]
