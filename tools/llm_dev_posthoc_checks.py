"""Checks added after the main dev results were known (18 Dec 2026). POST HOC, saved outputs only, no model calls.
The pre-specified scripts (analyze_llm_dev.py, llm_dev_extra.py) are unchanged.

  python tools/llm_dev_posthoc_checks.py RUN_DIR CKPT_DIR OUT.json
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_llm_dev as A  # noqa: E402
from llm_dev_extra import by_n  # noqa: E402
from llm_dev_posthoc import ROOT, decisions, load, shares  # noqa: E402


def strict(est, diag, base, ns, reps, items, K) -> dict:
    """Fail loudly on any gap that the main script could let through (missing rep, missing n, NaN with valid decisions)."""
    want = pd.MultiIndex.from_product([ns, range(reps), sorted(items)], names=A.KEY)
    a = est[est["method"] == "ai_only_B0"]
    for name, d in (("ai_only", a), *((m, base[base["method"] == m]) for m in base["method"].unique())):
        idx = pd.MultiIndex.from_frame(d[A.KEY])
        if idx.has_duplicates or set(idx) != set(want):
            raise SystemExit(f"schedule mismatch: {name}")
        if not np.isfinite(d["est"]).all():
            raise SystemExit(f"non-finite estimate: {name}")
    if set(zip(diag["n"], diag["rep"])) != {(n, r) for n in ns for r in range(reps)} or len(diag) != len(ns) * reps:
        raise SystemExit("diagnostics schedule mismatch")
    if not (diag["K"] == K).all() or (a["K_valid"] <= 0).any() or a["fallback"].astype(bool).any():
        raise SystemExit("K, K_valid or fallback problem")
    if (pd.concat([a, base]).groupby(["n", "rep"])["sample_hash"].nunique() != 1).any():
        raise SystemExit("sample hash differs inside a rep")
    return {"cells_per_arm": len(want), "diagnostics_rows": len(diag), "baseline_methods": sorted(base["method"].unique()), "ok": True}


def main() -> None:
    d, ck, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    est, diag, base = (pd.read_csv(d / f"dev_main_{f}.csv") for f in ("llm_estimates", "llm_diagnostics", "baselines"))
    ns, reps, items = sorted(est["n"].unique()), est["rep"].nunique(), est["item"].unique()
    r = {"label": "POST HOC", "schedule": strict(est, diag, base, ns, reps, items, int(diag["K"].iloc[0]))}
    m = A.build(est, base)
    t, y = m["truth"].to_numpy(), m["ybar"].to_numpy()
    w, k = A.tune(m, m["dbar"]), A.tune(m, 0.5)
    combo, shrink = by_n(m, w, m["dbar"]), by_n(m, k, 0.5)
    get = lambda df, meth, col="est": m.set_index(A.KEY).index.map(df[df["method"] == meth].set_index(A.KEY)[col]).to_numpy(float)
    rows = [A.compare(m, y, get(base, b), f"sample_mean vs {b}") for b in ("shrink_fixed", "shrink_devprior", "param_gen", "bootstrap")]
    rows += [A.compare(m, combo, by_n(m, w, c), f"combo vs constant {c:g}, same w") for c in (0.0, 0.5, 1.0)]
    for meth in sorted(x for x in est["method"].unique() if x.startswith("ai_only_B0@pw:")):
        alt = by_n(m, w, pd.Series(get(est, meth), index=m.index))
        s = meth.split(":", 1)[1]
        rows += [A.compare(m, shrink, alt, f"PRICE {s}: tuned shrink vs combo"), A.compare(m, combo, alt, f"PRICE {s}: change in combo")]
    raw, clip = get(est, "synthcorr_B0", "est_unclipped"), get(est, "synthcorr_B0")
    f = y + m["dbar"].to_numpy() - raw
    g = m.assign(e2=(y - t) ** 2, u2=(m["dbar"] - t) ** 2, eu=(y - t) * (m["dbar"] - t), raw=(raw - t) ** 2, clip=(clip - t) ** 2,
                 clipped=np.abs(raw - clip) > 1e-12, f_y=f - y, f_t=f - t, d_t=m["dbar"] - t).groupby("n")
    q = g[["e2", "u2", "eu", "raw", "clip", "clipped", "f_y", "f_t", "d_t"]].mean()
    q["w_opt_cont"] = q.index * (q["e2"] - q["eu"]) / (q["u2"] - q["eu"])
    r["comparisons"] = json.loads(pd.concat(rows).round(6).to_json(orient="records"))
    r["moments"] = json.loads(q.reset_index().round(6).to_json(orient="records"))
    ok = [n for n in ns if n <= 20]
    reg = pd.read_csv(ROOT / "configs/tableA4_products.csv").set_index("a4_row")["regular_price"].to_dict()
    pro = [p for p in load(next(ck.rglob("profiles.jsonl"))) if p["meta"]["gen"] == 0 and p["meta"]["n"] in ok and p["status"] == "ok"]
    dec = decisions([x for x in load(next(ck.rglob("decisions.jsonl"))) if x["meta"]["n"] in ok], reg)
    r["valid_n"] = {"ns": [int(n) for n in ok], "profiles": len(pro), "shares": shares([p["value"] for p in pro]), "yes_by_level": dec["yes_by_level"],
                    "rows": dec["rows"], "attempts": int(sum(p["attempts"] for p in pro))}
    out.write_text(json.dumps(r, default=float), encoding="utf-8")
    print("written", out, r["schedule"])


if __name__ == "__main__":
    main()
