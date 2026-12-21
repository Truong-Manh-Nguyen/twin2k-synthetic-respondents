"""Exploratory and descriptive checks on the saved per-product test results. Outside the protocol; no model calls.

  python tools/posthoc_product_checks.py --per-product test_per_product.csv --out OUT_DIR

Written on 2026-12-21, after the test results were known. It only reads
test_per_product.csv, which the frozen test analysis wrote (one row per n and product). Nothing here changes a frozen
weight, an estimate or the decision rule.

Outputs (CSV):
  posthoc_forecasts.csv  level bias, RMSE and rank correlation of the two LLM forecasts on product means:
                         dbar (synthetic profiles) and fbar (the model answering for the real people in S)
  posthoc_ttests.csv     paired t-test across the ten products (df = 9) of the per-product mean difference
                         SE(reference) - SE(arm); two-sided p, no multiplicity correction
  posthoc_rmse.csv       root mean squared error of every arm, in percentage points
Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

PAIRS = [  # label, reference column, arm column
    ("H1: combo vs shrink_k", "mse_shrink_k", "mse_combo"),
    ("H2a: calibrated vs shrink_k", "mse_shrink_k", "mse_calibrated"),
    ("H2b: PPI-inspired vs shrink_k", "mse_shrink_k", "mse_ppi"),
    ("H3: XGBoost prior vs dev prior", "mse_devprior_prior", "mse_xgb_prior"),
    ("combo vs dev prior", "mse_devprior_prior", "mse_combo"),
    ("calibrated vs dev prior", "mse_devprior_prior", "mse_calibrated"),
    ("combo vs Beta(1,1)", "mse_shrink_fixed", "mse_combo"),
]
DEV_PRIOR = 2894 / 6790   # share of Yes among all development answers; the centre of the dev prior at test


def mean(x):
    return sum(x) / len(x)


def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    out, i = [0.0] * len(x), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def pearson(a, b):
    ma, mb = mean(a), mean(b)
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return sab / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))


def t_two_sided_p(t, df, steps=200_000):
    """Two-sided p-value of Student's t: 1 minus the density integrated over [-|t|, |t|] with Simpson's rule."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    h = abs(t) / steps
    s = sum((1 if i in (0, steps) else 4 if i % 2 else 2) * (1 + (i * h) ** 2 / df) ** (-(df + 1) / 2)
            for i in range(steps + 1))
    return max(0.0, 1 - 2 * c * s * h / 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-product", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(a.per_product, encoding="utf-8"))]
    by_n = {}
    for r in rows:
        by_n.setdefault(int(r["n"]), []).append(r)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def write(name, header, data):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(data)
        print(name)
        print("  " + ", ".join(header))
        for d in data:
            print("  " + ", ".join(f"{x:.5g}" if isinstance(x, float) else str(x) for x in d))

    fc = []
    for n, rs in sorted(by_n.items()):
        truth = [r["truth"] for r in rs]
        for col in ("dbar", "fbar"):
            e = [r[col] - r["truth"] for r in rs]
            fc.append([n, col, mean(e), math.sqrt(mean([x * x for x in e])),
                       pearson(ranks([r[col] for r in rs]), ranks(truth)), sum(x > 0 for x in e), len(e)])
    write("posthoc_forecasts.csv", ["n", "forecast", "level_bias", "rmse_product_means", "rank_corr",
                                    "products_over", "products"], fc)

    tt = []
    for label, ref, arm in PAIRS:
        for n, rs in sorted(by_n.items()):
            d = [r[ref] - r[arm] for r in rs]
            m = mean(d)
            se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
            tt.append([label, n, m, m / se, t_two_sided_p(m / se, len(d) - 1), sum(x < 0 for x in d), len(d)])
    write("posthoc_ttests.csv", ["comparison", "n", "delta", "t_df9", "p_two_sided", "products_arm_worse", "products"], tt)

    arms = [c for c in rows[0] if c.startswith("mse_")]
    write("posthoc_rmse.csv", ["n"] + [c[4:] for c in arms],
          [[n] + [100 * math.sqrt(mean([r[c] for r in rs])) for c in arms] for n, rs in sorted(by_n.items())])

    truth = [r["truth"] for r in next(iter(by_n.values()))]
    v = mean([p * (1 - p) for p in truth])
    for name, c in (("0.5", 0.5), ("dev prior", DEV_PRIOR)):
        mse = mean([(c - p) ** 2 for p in truth])
        print(f"constant {name} = {c:.4f}: RMSE {100 * math.sqrt(mse):.2f} points, worth v/x^2 = {v / mse:.2f} respondents")


if __name__ == "__main__":
    main()
