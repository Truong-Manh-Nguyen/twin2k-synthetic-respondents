import pandas as pd

from scr import data as D
from scr import parse
from scr.prepare import DOC_PRODUCTS


def test_structural_audit_on_fixture(bundle):
    rep = D.run_structural_audit(bundle, pd.read_csv(DOC_PRODUCTS))
    assert rep["qid9_present"] == {"w13": 40, "w4": 40}
    assert rep["prices"]["w3_equals_w4_string_pids"] == 320
    assert rep["prices"]["w4_test"]["levels_per_index"] == [11]
    assert rep["prices"]["w4_test"]["all_grids_include_zero"]
    assert rep["prices"]["same_grid_w3_vs_w4_test"]
    p = rep["prices"]["w4_test"]
    assert p["ok"] + p["missing"] + p["conflict"] == p["cells"] == 320 * 40
    assert rep["catalog_qid9"]["n_entries"] == 40      # catalogue holds ONE literal rendering (no piping)
    idn = rep["identity"]
    assert idn["persons"] == idn["persons_verified"] == 320 and idn["cells_ok"] == 320 * 40
    assert idn["key_grid_w4_test"]["all_equal_own_a4_grid"] and idn["key_grid_w4_test"]["keys_sharing_grid"] == 6
    chk = D.check_external(rep)
    assert set(chk.columns) == {"check", "expected", "observed", "pass"}
    assert not chk.set_index("check").loc["shapes.w13", "pass"]      # fixture != real revision


def test_doc_identity_test_logic():
    doc = pd.DataFrame({"doc_index": [1, 2], "doc_example_price": ["$1.00", "$0.00"]})
    r = D.doc_price_identity_test(doc, {1: (0, 100, 150), 2: (0, 200)})
    assert r["nonzero_unique_to_own_grid"] == 1 and r["in_own_grid"] == 2


def test_price_attribution_is_dev_only_diagnostic(bundle, ctx):
    """Software check only. Canonical keys (A4 row) on both sides; dev roles x dev items; the output
    flag is 'diagnostic_favoured' (never enables E2)."""
    assert ctx.gate_open
    yl = ctx.guard.outcomes(ctx.y_long, {"dev_frame", "dev_truth"}, set(ctx.lock["products"]["dev_products"]))
    cells = {"w4_test": parse.price_cells(bundle.raw_w4, "randDollarsString_test")[0]}
    out = D.price_attribution_test(yl, cells).set_index("source")
    assert "diagnostic_favoured" in out.columns and "supported" not in out.columns
    assert out.loc["w4_test", "z"] < 0          # fixture outcomes decrease in price
