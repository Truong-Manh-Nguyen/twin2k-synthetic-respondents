"""SYNTHETIC fixtures mimicking the Twin-2K-500 schema as reported by the external CPU Colab audit
(revision f883165a). INVENTED DATA: software tests only; no real participant data.

Emulated (revision 2): QID9_k = k-th DISPLAYED question, product order permuted per person; canonical
product = Table A4 row; rendered wave4_Q_wave4_A blocks (wave_split chunk parquet) name the product
and a price; legacy randDollarsString (W3 == W4) lists key:$price in display order; W4
randDollarsString_test has a junk prefix, mostly the same tokens, some missing/conflicting; 11-level
A4 grids (0-200% step 20%); W3 repeat of the 40 items in the W1-3 file with its own order.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scr.identity import a4_grid, load_a4   # noqa: E402

DEMO_OPTS = {
    "QID11": ["Northeast (PA, NY, NJ, RI, CT, MA, VT, NH, ME)", "Midwest", "South", "West", "Pacific (HI, AK)"],
    "QID12": ["Male", "Female"], "QID13": ["18-29", "30-49", "50-64", "65+"],
    "QID14": ["Less than high school", "High school graduate", "Some college, no degree", "Associate's degree",
              "College graduate/some postgrad", "Postgraduate"],
    "QID15": ["White", "Black", "Asian", "Hispanic", "Other"], "QID16": ["Yes", "No"],
    "QID17": ["Married", "Living with a partner", "Divorced", "Separated", "Widowed", "Never been married"],
    "QID18": ["Protestant", "Roman Catholic", "Mormon", "Orthodox", "Jewish", "Muslim", "Buddhist", "Hindu",
              "Atheist", "Agnostic", "Other", "Nothing in particular"],
    "QID19": ["More than once a week", "Once a week", "Once or twice a month", "A few times a year", "Seldom", "Never"],
    "QID20": ["Republican", "Democrat", "Independent", "Something else"],
    "QID21": ["Less than $30,000", "$30,000-$50,000", "$50,000-$75,000", "$75,000-$100,000", "$100,000 or more"],
    "QID22": ["Very conservative", "Conservative", "Moderate", "Liberal", "Very liberal"],
    "QID23": ["1", "2", "3", "4", "More than 4"],
    "QID24": ["Full-time employment", "Part-time employment", "Unemployed", "Self-employed", "Home-maker", "Student", "Retired"],
}
YES, NO = "Yes, I would purchase the product", "No, I would not purchase the product"
TEXT = ("Please consider the following product category: {c}. Suppose you are in a grocery store, and you see the "
        "following product in that category: {p}. The product is priced at: {price}. Would you or would you not "
        "purchase this product?")


def fmt(c):
    return "$0 (product is free)" if c == 0 else f"${c / 100:.2f}"


def rendered_block(order, cents, answers, a4):
    qs = []
    for k, (row, c, a) in enumerate(zip(order, cents, answers), 1):
        r = a4.set_index("a4_row").loc[row]
        qs.append({"QuestionID": f"QID9_{k}", "QuestionType": "MC", "Settings": {"Selector": "SAVR"},
                   "QuestionText": TEXT.format(c=r.category, p=r["product"], price=fmt(c)),
                   "Options": [YES, NO], "Answers": {"SelectedByPosition": None if a is None else (1 if a else 2),
                                                     "SelectedText": None if a is None else (YES if a else NO)}})
    return json.dumps([{"ElementType": "Block", "BlockName": "Product Preferences - Pricing", "Questions": qs}])


def write_csv(path, header, rows, meta_rows=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for m in meta_rows or []:
            w.writerow(m)
        w.writerows(rows)


def main(out: str, n: int = 400, seed: int = 7):
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(seed)
    out = Path(out)
    a4 = load_a4()
    grids = {int(r.a4_row): a4_grid(float(r.regular_price)) for r in a4.itertuples()}
    pids = [str(1000 + 7 * i) for i in range(n)]
    base = rng.normal(0, 1, 41)
    demo = {q: rng.integers(1, len(o) + 1, n) for q, o in DEMO_OPTS.items()}
    rich = (demo["QID21"] >= 4).astype(float)
    orders4 = [list(rng.permutation(np.arange(1, 41))) for _ in range(n)]
    orders3 = [list(rng.permutation(np.arange(1, 41))) for _ in range(n)]
    lvl = rng.integers(0, 11, (n, 41))                      # legacy price level per (person, product)
    cents = {(p, j): grids[j][lvl[p, j]] for p in range(n) for j in range(1, 41)}
    def resp(p, j, rep):
        eta = base[j] + 0.6 * rich[p] - 1.5 * (lvl[p, j] / 5 - 1) + (0.3 if rep else 0)
        return int(rng.random() < 1 / (1 + np.exp(-eta)))
    y4 = {(p, j): resp(p, j, False) for p in range(n) for j in range(1, 41)}
    y3 = {(p, j): resp(p, j, True) for p in range(n) for j in range(1, 41)}
    miss = rng.random((n, 41)) < 0.01
    # clean files (QID9_k = display position k)
    h13 = ["pid"] + list(DEMO_OPTS) + [f"QID{200 + k}" for k in range(5)] + [f"QID9_{k}" for k in range(1, 41)]
    rows13 = [[pids[p]] + [str(demo[q][p]) for q in DEMO_OPTS] + [str(rng.integers(1, 6)) for _ in range(5)]
              + [str(1 if y3[(p, orders3[p][k - 1])] else 2) for k in range(1, 41)] for p in range(n)]
    def code4(p, k):
        j = orders4[p][k - 1]
        return "" if miss[p, j] else str(1 if y4[(p, j)] else 2)
    h4 = ["pid"] + [f"QID{300 + k}" for k in range(5)] + [f"QID9_{k}" for k in range(1, 41)]
    rows4 = [[pids[p]] + [str(rng.integers(1, 6)) for _ in range(5)] + [code4(p, k) for k in range(1, 41)] for p in range(n)]
    sub = out / "question_catalog_and_human_response_csv"
    order = rng.permutation(n)
    write_csv(sub / "wave1_3_response.csv", h13, [rows13[i] for i in order])     # different row order
    write_csv(sub / "wave4_response.csv", h4, rows4)
    cat = [{"QuestionID": q, "QuestionText": f"(fixture) {q}", "QuestionType": "MC", "Options": o,
            "BlockName": "Demographics", "source": "wave1_3_persona_json", "csv_columns": [q]} for q, o in DEMO_OPTS.items()]
    for k in range(1, 41):          # one rendering (person 0), as in the real catalogue
        j = orders4[0][k - 1]
        r = a4.set_index("a4_row").loc[j]
        cat.append({"QuestionID": f"QID9_{k}", "QuestionType": "MC", "Options": [YES, NO],
                    "QuestionText": TEXT.format(c=r.category, p=r["product"], price=fmt(cents[(0, j)])),
                    "BlockName": "Product Preferences - Pricing", "source": "wave4_Q_wave1_3_A", "csv_columns": [f"QID9_{k}"]})
    (sub / "question_catalog.json").write_text(json.dumps(cat, indent=1))
    # price strings in DISPLAY order with explicit product keys
    def legacy(p, ordr):
        return ";".join(f"{j}:{fmt(cents[(p, j)]).split(' ')[0]}" for j in ordr)
    def test_string(p):
        toks = [f"{j}:${cents[(p, j)] / 100:.2f}" for j in orders4[p]]
        u = rng.random()
        if u < 0.03:
            del toks[int(rng.integers(0, 40))]
        elif u < 0.06:
            i = int(rng.integers(0, 40))
            toks.insert(i + 1, toks[i].split(":")[0] + ":$" + f"{(cents[(p, orders4[p][i])] + 37) / 100:.2f}")
        return '`"""`;' + ";".join(toks)
    s_leg = [legacy(p, orders4[p]) for p in range(n)]
    s_test = [test_string(p) for p in range(n)]
    hraw = ["StartDate", "TWIN_ID", "randDollarsString", "randDollarsString_test"] + [f"{k}_Q295" for k in range(1, 41)]
    meta1 = ["Start Date", "TWIN_ID", "randDollarsString", "randDollarsString_test"] + [f"{k}_question" for k in range(1, 41)]
    meta2 = ['{"ImportId":"x"}'] * len(hraw)
    num_rows = [["2025-01-01", pids[p], s_leg[p], s_test[p]] + rows4[p][6:] for p in range(n)]
    lab_rows = [["2025-01-01", pids[p], s_leg[p], s_test[p]] + ["" if v == "" else (YES if v == "1" else NO) for v in rows4[p][6:]]
                for p in range(n)]
    write_csv(out / "raw_data" / "wave_4_numbers_anonymized.csv", hraw, num_rows[::-1], [meta1, meta2])
    write_csv(out / "raw_data" / "wave_4_labels_anonymized.csv", hraw, lab_rows, [meta1, meta2])
    h3 = ["TWIN_ID", "randDollarsString"] + [f"{k}_choice questions" for k in range(1, 41)]
    rows3 = [[pids[p], s_leg[p]] + [str(1 if y3[(p, orders4[p][k - 1])] else 2) for k in range(1, 41)] for p in range(n)]
    write_csv(out / "raw_data" / "wave_3_numbers_anonymized.csv", h3, rows3, [h3, ['{"ImportId":"x"}'] * len(h3)])
    # raw W1 LABELS export: export tags Q11..Q24 (as in the real file per the external audit) + ImportId row
    qids = list(DEMO_OPTS)
    h1 = ["StartDate", "TWIN_ID"] + [q.replace("QID", "Q") for q in qids]
    m1 = ["Start Date", "TWIN_ID"] + [f"(fixture) {q}" for q in qids]
    m2 = ['{"ImportId":"startDate"}', '{"ImportId":"TWIN_ID"}'] + [json.dumps({"ImportId": q}) for q in qids]
    rows1 = [["2025-01-01", pids[p]] + [DEMO_OPTS[q][demo[q][p] - 1] for q in qids] for p in range(n)]
    write_csv(out / "raw_data" / "wave_1_labels_anonymized.csv", h1, rows1[::-1], [m1, m2])
    # wave_split chunks: pid, wave4_Q_wave4_A (+ a column that must never be read)
    blocks = [rendered_block(orders4[p], [cents[(p, j)] for j in orders4[p]],
                             [None if miss[p, j] else bool(y4[(p, j)]) for j in orders4[p]], a4) for p in range(n)]
    ch = out / "wave_split" / "chunks"
    ch.mkdir(parents=True, exist_ok=True)
    half = n // 2
    for c, (a, b) in enumerate(((0, half), (half, n))):
        pq.write_table(pa.table({"pid": pids[a:b], "wave4_Q_wave4_A": blocks[a:b],
                                 "wave1_3_persona_json": ["MUST_NOT_BE_READ"] * (b - a)}),
                       ch / f"wave_persona_chunk_{c}.parquet")
    (out / "FIXTURE_README.txt").write_text("SYNTHETIC FIXTURE DATA (fixtures/make_fixtures.py). Not real participants.\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fixtures/data")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    print(main(a.out, a.n, a.seed))
