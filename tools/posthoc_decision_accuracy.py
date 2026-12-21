"""Exploratory share of correct launch decisions on the saved test estimates. Outside the protocol; no model calls.

  python tools/posthoc_decision_accuracy.py --estimates results/test_analysis/test_main_llm_estimates.csv --out OUT_DIR

Written on 2026-12-21, after the test results were known. A decision is "launch" if the estimated purchase rate is at
least the threshold, and it is correct if the benchmark rate falls on the same side. The share is taken over 10 products
x 30 samples per n. "always" and "never" are the rules that launch every product or none. The weights are the frozen
ones (k = 5, 5, 10 at n = 5, 10, 20; combo weight 1). Nothing here changes a frozen weight or the decision rule.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

K_SHRINK = {5: 5, 10: 5, 20: 10}     # frozen shrink_k weights in the technically valid cells
W_COMBO = 1
THRESHOLDS = (0.3, 0.4, 0.5)
EPS = 1e-9                           # an estimate equal to the threshold counts as "launch"


def table(est: pd.DataFrame) -> pd.DataFrame:
    key = ["n", "rep", "item"]
    est = est[est["n"].isin(K_SHRINK)]
    d = est[est["method"] == "combo_B0_l0"].set_index(key)[["est", "truth"]].rename(columns={"est": "sample_mean"})
    d["llm_only"] = est[est["method"] == "ai_only_B0"].set_index(key)["est"]
    d = d.reset_index()
    if d.isna().any().any() or not (d.groupby("n").size() == 300).all():
        raise ValueError("expected 300 complete rows per n")
    k = d["n"].map(K_SHRINK)
    d["shrink_k"] = (d["n"] * d["sample_mean"] + k * 0.5) / (d["n"] + k)
    d["combo"] = (d["n"] * d["sample_mean"] + W_COMBO * d["llm_only"]) / (d["n"] + W_COMBO)
    rows = []
    for t in THRESHOLDS:
        good = d["truth"] >= t - EPS
        for n, g in d.groupby("n"):
            r = {"threshold": t, "n": n, "products_above": int(g.loc[good[g.index], "item"].nunique())}
            for m in ("sample_mean", "shrink_k", "combo", "llm_only"):
                r[m] = round(100 * ((g[m] >= t - EPS) == good[g.index]).mean(), 1)
            r["always"] = round(100 * good[g.index].mean(), 1)
            r["never"] = round(100 - r["always"], 1)
            rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimates", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = table(pd.read_csv(a.estimates))
    r.to_csv(out / "posthoc_decision_accuracy.csv", index=False, lineterminator="\n")
    print(r.to_string(index=False))
