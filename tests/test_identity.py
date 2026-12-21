"""Canonical product identity. Two-person permuted fixture built by hand.
SYNTHETIC: software tests only."""
import json

import numpy as np
import pandas as pd
import pytest

from scr import identity as I
from scr import parse
from make_fixtures import NO, TEXT, YES, fmt

A4 = I.load_a4()
ROW = A4.set_index("a4_row")


def block(order, cents=None, answers=None, dup_name_at=None):
    qs = []
    for k, j in enumerate(order, 1):
        jj = order[0] if dup_name_at == k else j
        c = (cents or {}).get(j, I.a4_grid(float(ROW.loc[j, "regular_price"]))[5])
        a = (answers or {}).get(j)
        qs.append({"QuestionID": f"QID9_{k}", "QuestionText": TEXT.format(c=ROW.loc[jj, "category"],
                   p=ROW.loc[jj, "product"], price=fmt(c)),
                   "Answers": {"SelectedText": None if a is None else (YES if a else NO)}})
    return json.dumps([{"ElementType": "Block", "Questions": qs}])


ORD_A = list(range(1, 41))
ORD_B = [15, 14, 34, 4, 29, 10] + [j for j in range(40, 0, -1) if j not in (15, 14, 34, 4, 29, 10)]


def test_a4_grid_and_ties():
    assert len(A4) == 40 and A4["a4_row"].tolist() == list(range(1, 41))
    g = {int(r.a4_row): I.a4_grid(float(r.regular_price)) for r in A4.itertuples()}
    assert all(len(v) == 11 and v[0] == 0 for v in g.values())
    assert g[14] == g[15] and g[4] == g[34] and g[10] == g[29]
    assert sum(1 for j in g for i in g if i != j and g[i] == g[j]) == 6       # 3 pairs, both directions
    assert g[14][10] == 1296 and g[14][1] == 130                             # 0.2 * 6.48 = 1.296 -> 1.30


def test_two_person_permuted_mapping_and_ties_resolved_by_name():
    cells, persons = I.build_canonical_map({"A": block(ORD_A), "B": block(ORD_B)}, A4)
    assert persons["verified"].all()
    b = cells[cells.pid == "B"].set_index("k")["a4_row"]
    assert b[1] == 15 and b[2] == 14 and b[3] == 34 and b[4] == 4 and b[5] == 29 and b[6] == 10
    a = cells[cells.pid == "A"].set_index("k")["a4_row"]
    assert (a.index == a.values).all()
    assert (cells.groupby("pid")["a4_row"].nunique() == 40).all()


def test_duplicate_product_unverified_and_excluded_from_join():
    cells, persons = I.build_canonical_map({"A": block(ORD_A), "C": block(ORD_A, dup_name_at=7)}, A4)
    v = persons.set_index("pid")["verified"]
    assert v["A"] and not v["C"]
    w4 = pd.DataFrame({"pid": ["A", "C"], **{f"QID9_{k}": ["1", "2"] for k in range(1, 41)}})
    y = I.remap_answers(w4, cells, {"1": 1.0, "2": 0.0}, None, None)
    assert set(y["pid"]) == {"A"}


def test_answers_follow_the_product_not_the_position():
    ans_b = {j: (j % 3 == 0) for j in range(1, 41)}
    cells, _ = I.build_canonical_map({"B": block(ORD_B, answers=ans_b)}, A4)
    w4 = pd.DataFrame({"pid": ["B"], **{f"QID9_{k}": ["1" if ans_b[j] else "2"] for k, j in enumerate(ORD_B, 1)}})
    y = I.remap_answers(w4, cells, {"1": 1.0, "2": 0.0}, None, None).set_index("item")["y"]
    assert all(y[j] == float(ans_b[j]) for j in range(1, 41))


def test_answers_never_used_by_mapping():
    c1, _ = I.build_canonical_map({"B": block(ORD_B, answers={j: True for j in range(1, 41)})}, A4)
    c2, _ = I.build_canonical_map({"B": block(ORD_B, answers={j: False for j in range(1, 41)})}, A4)
    pd.testing.assert_frame_equal(c1, c2)


def test_token_crosscheck_detects_misorder():
    cells, _ = I.build_canonical_map({"B": block(ORD_B)}, A4)
    good = ";".join(f"{j}:$1.00" for j in ORD_B)
    bad = ";".join(f"{j}:$1.00" for j in ORD_A)
    for s, ok in ((good, 40), (bad, None)):
        tok = I.token_order(pd.DataFrame({"pid": ["B"], "s": [s]}), "s")
        r = I.crosscheck_tokens(cells, tok)
        assert r["persons"] == 1 and r["cells"] == 40
        assert (r["key_equals_rendered_item"] == 40) == (ok == 40)


def test_unknown_name_not_matched():
    m = I.A4Matcher(A4)
    assert m.match("Some Other Product") == []
    assert m.match(ROW.loc[14, "product"].replace("’", "'")) == [14]


def test_fixture_context_uses_canonical_items(ctx, bundle):
    """End to end on the synthetic fixture: y_long items are A4 rows, linkage verified on dev only."""
    assert ctx.gate_open
    assert set(ctx.y_long["item"]) <= set(range(1, 41))
    assert (ctx.y_long.groupby("pid")["item"].nunique() <= 40).all()
