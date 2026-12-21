"""Pre-specified analysis of the MAIN LLM runs (PROTOCOL v1.5 §7a; safeguards v1.7 §7c). No model calls.

Input: the run_llm estimates and diagnostics plus the run_baselines rows of the SAME schedule.
  python tools/analyze_llm_dev.py --estimates est.csv --diagnostics diag.csv --baselines base.csv --out DIR
The combination is written with a fixed effective weight w (= lambda * K_valid), on the same grid as shrink_k:
  combo_w = (n * ybar + w * dbar) / (n + w);  shrink_w = (n * ybar + w * 0.5) / (n + w).

v1.7 safeguards, added after the main dev run:
* the schedule is built independently (ns x reps x items) and every arm must hold exactly one finite row per cell;
* one diagnostics row per (n, rep) with the expected K; one real sample per (n, rep) across products;
* a non-finite synthetic mean is accepted ONLY for a flagged K_valid = 0 cell (pre-specified fallback to the sample
  mean), and that n then fails technically; any other non-finite input raises before tuning;
* invalid-decision denominator = synthetic decisions + real-profile decisions actually requested (B1 has none);
  copy rate = copies / valid profiles;
* one ordered status per n: technical failure takes priority over the statistical rule.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scr.estimators import tune_per_n  # noqa: E402

W = (0.0, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
KEY = ["n", "rep", "item"]
LIMITS = {"invalid_profile_rate": 0.20, "copy_rate": 0.20, "invalid_decision_rate": 0.05, "fallback_rate": 0.0}
N_BOOT, SEED = 10000, 0            # one bootstrap routine (compare) for every table


def schedule(ns, reps: int, items) -> pd.DataFrame:
    return pd.MultiIndex.from_product([sorted(int(n) for n in ns), range(int(reps)), sorted(int(j) for j in items)],
                                      names=KEY).to_frame(index=False)


def infer_schedule(est: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Rectangle spanned by the union of observed ns, reps and items: a dropped rep, n or product is a gap."""
    u = pd.concat([est[KEY], base[KEY]])
    return schedule(u["n"].unique(), int(u["rep"].max()) + 1, u["item"].unique())


def _exact(df: pd.DataFrame, sched: pd.DataFrame, what: str) -> None:
    if df.duplicated(KEY).any():
        raise ValueError(f"duplicated (n, rep, item) rows in {what}")
    got = set(map(tuple, df[KEY].astype(int).to_numpy()))
    exp = set(map(tuple, sched[KEY].astype(int).to_numpy()))
    if got != exp:
        raise ValueError(f"{what} does not cover the same schedule: {len(exp - got)} missing, {len(got - exp)} unexpected")


def build(est: pd.DataFrame, base: pd.DataFrame, sched: pd.DataFrame | None = None) -> pd.DataFrame:
    sched = infer_schedule(est, base) if sched is None else sched
    ac = KEY + ["est", "K_valid", "truth", "sample_hash"] + [c for c in ("fallback", "fbar_real", "n_real_valid") if c in est]
    a = est[est["method"] == "ai_only_B0"][ac].rename(columns={"est": "dbar"})
    b = base[base["method"] == "sample_mean"][KEY + ["est", "truth", "sample_hash"]].rename(columns={"est": "ybar"})
    _exact(a, sched, "LLM rows")
    _exact(b, sched, "baselines")
    m = a.merge(b, on=KEY, suffixes=("", "_b"))
    if (m["sample_hash"] != m["sample_hash_b"]).any() or not np.allclose(m["truth"], m["truth_b"]):
        raise ValueError("real sample or truth differs between the LLM rows and the baselines")
    if (m.groupby(["n", "rep"])["sample_hash"].nunique() != 1).any():
        raise ValueError("more than one real sample within an (n, rep)")
    if (m.groupby("item")["truth"].nunique() != 1).any():
        raise ValueError("truth differs across cells of one product")
    if not np.isfinite(m[["ybar", "truth"]].to_numpy(float)).all():
        raise ValueError("non-finite sample mean or truth")
    if "fallback" not in m:
        m["fallback"] = ~np.isfinite(m["dbar"].to_numpy(float))
    m["fallback"] = m["fallback"].astype(bool)
    bad = ~np.isfinite(m["dbar"].to_numpy(float)) & ~(m["fallback"] & (m["K_valid"] == 0))
    if bad.any():
        raise ValueError(f"{int(bad.sum())} non-finite synthetic means without a flagged K_valid = 0 fallback")
    if (np.isfinite(m["dbar"].to_numpy(float)) & m["fallback"].to_numpy()).any():
        raise ValueError("fallback flagged on a cell with a finite synthetic mean")
    return m.drop(columns=["sample_hash_b", "truth_b"]).sort_values(KEY).reset_index(drop=True)


def arm(m: pd.DataFrame, w: float, anchor) -> np.ndarray:
    """(n ybar + w anchor) / (n + w). The only substitution: a flagged K_valid = 0 cell uses the sample mean
    (pre-specified; that n fails technically). Anything else non-finite raises."""
    a = np.broadcast_to(np.asarray(anchor, float), (len(m),)).copy()
    fb = m["fallback"].to_numpy(bool) if "fallback" in m else np.zeros(len(m), bool)
    nonfin = ~np.isfinite(a)
    if (nonfin & ~fb).any():
        raise ValueError("non-finite anchor outside a flagged fallback cell")
    n, y = m["n"].to_numpy(float), m["ybar"].to_numpy(float)
    return np.where(nonfin, y, (n * y + w * np.where(nonfin, 0.0, a)) / (n + w))


def tune(m: pd.DataFrame, anchor, grid=W) -> dict[int, float]:
    r = pd.concat([m[KEY + ["truth"]].assign(est=arm(m, w, anchor), param=w) for w in grid])
    if not np.isfinite(r["est"]).all():
        raise ValueError("non-finite estimate in tuning")   # never skipped silently
    return tune_per_n(r, "param")


def pick(m: pd.DataFrame, par: dict[int, float], anchor) -> np.ndarray:
    missing = sorted(set(int(n) for n in m["n"].unique()) - set(int(n) for n in par))
    if missing:
        raise ValueError(f"no tuned weight for n = {missing}")
    out = np.full(len(m), np.nan)
    for n, w in par.items():
        out = np.where(m["n"].to_numpy() == int(n), arm(m, float(w), anchor), out)
    return out


def compare(m: pd.DataFrame, ref: np.ndarray, new: np.ndarray, label: str, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Delta = SE(ref) - SE(new); positive = `new` is better. Rep-block interval plus product-level robustness."""
    ref, new = np.asarray(ref, float), np.asarray(new, float)
    if not (np.isfinite(ref).all() and np.isfinite(new).all()):
        raise ValueError(f"non-finite estimate in comparison {label!r}")
    d = m[KEY].assign(d=(ref - m["truth"]) ** 2 - (new - m["truth"]) ** 2)
    rng, rows = np.random.default_rng(seed), []
    for n, g in d.groupby("n"):
        M = g.pivot(index="rep", columns="item", values="d").to_numpy()
        if not np.isfinite(M).all():
            raise ValueError("incomplete rep x product table")
        rb, v = M.mean(1), M.mean(0)
        bt = rb[rng.integers(0, len(rb), (n_boot, len(rb)))].mean(1)
        lo, hi = np.quantile(bt, [.025, .975])
        lopo = [np.delete(v, j).mean() for j in range(len(v))]
        rows.append({"comparison": label, "n": n, "delta": v.mean(), "lo": lo, "hi": hi, "products_improved": int((v > 0).sum()),
                     "products": len(v), "lopo_min": min(lopo), "lopo_max": max(lopo),
                     "better_by_rule": bool(lo > 0 and (v > 0).mean() >= .7 and min(lopo) > 0)})
    return pd.DataFrame(rows)


def diagnostics(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for n, g in m.groupby("n"):
        g = g[np.isfinite(g["dbar"])]
        p = g.groupby("item").agg(d=("dbar", "mean"), t=("truth", "first"))
        c = g.groupby("item")[["ybar", "dbar"]].apply(lambda q: pd.Series({"cov": q["ybar"].cov(q["dbar"]), "var": q["dbar"].var()}))
        v = float((p["t"] * (1 - p["t"])).mean())
        x = float(np.sqrt(((g["dbar"] - g["truth"]) ** 2).mean()))
        rows.append({"n": n, "level_bias": float((p["d"] - p["t"]).mean()), "rank_corr": float(p["d"].rank().corr(p["t"].rank())),
                     "rmse_x": x, "rmse_of_constant_half": float(np.sqrt(((p["t"] - .5) ** 2).mean())), "v": v,
                     "worth_if_independent": v / x ** 2 if x > 0 else np.inf, "mean_cov_ybar_dbar": float(c["cov"].mean()),
                     "mean_var_dbar_across_reps": float(c["var"].mean())})
    return pd.DataFrame(rows)


def validity(est: pd.DataFrame, diag: pd.DataFrame, sched: pd.DataFrame | None = None, K: int | None = None) -> pd.DataFrame:
    a = est[est["method"].astype(str).str.fullmatch(r"ai_only_B[01]")]
    if a["method"].nunique() != 1:
        raise ValueError(f"expected exactly one branch of ai_only rows, got {sorted(a['method'].unique())}")
    if sched is None:
        sched = schedule(a["n"].unique(), int(a["rep"].max()) + 1, a["item"].unique())
    _exact(a, sched, "ai_only rows (validity)")
    nr = sched[["n", "rep"]].drop_duplicates()
    dg = diag[diag["gen"] == 0] if "gen" in diag else diag
    if dg.duplicated(["n", "rep"]).any():
        raise ValueError("duplicated diagnostics rows")
    if set(map(tuple, dg[["n", "rep"]].astype(int).to_numpy())) != set(map(tuple, nr.astype(int).to_numpy())):
        raise ValueError("diagnostics do not cover every (n, rep) of the schedule")
    if K is not None and (dg["K"] != K).any():
        raise ValueError(f"diagnostics K differs from the design K = {K}")
    rows = []
    for n in sorted(nr["n"].unique()):
        g, e = dg[dg["n"] == n], a[a["n"] == n]
        branch = e["branch"].iloc[0] if "branch" in e and len(e) else "B0"
        real = n if branch == "B0" else 0                  # real-profile decisions exist only in B0
        req = (e["K_used"] + real).sum()
        r = {"n": int(n), "invalid_profile_rate": 1 - g["valid_profiles"].sum() / g["K"].sum(),
             "copy_rate": g["copies_excluded"].sum() / max(g["valid_profiles"].sum(), 1),
             "invalid_decision_rate": e["decision_invalid"].sum() / req if req > 0 else 1.0,
             "fallback_rate": float(e["fallback"].astype(bool).mean())}
        rows.append({**r, "technically_valid": all(r[k] <= v for k, v in LIMITS.items())})
    return pd.DataFrame(rows)


def status(cmp_primary: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """One ordered outcome per n: technical failure first, then the statistical rule."""
    v = valid.set_index("n")["technically_valid"]
    rows = []
    for _, r in cmp_primary.iterrows():
        ok = bool(v.get(int(r["n"]), False))
        rows.append({"n": int(r["n"]), "outcome": "technical failure" if not ok else
                     ("better by rule" if r["better_by_rule"] else "no demonstrated gain")})
    return pd.DataFrame(rows)


def analyse(est: pd.DataFrame, diag: pd.DataFrame, base: pd.DataFrame, sched: pd.DataFrame | None = None,
            K: int | None = None) -> dict:
    m = build(est, base, sched)
    lam, k = tune(m, m["dbar"]), tune(m, 0.5)
    combo, shrink = pick(m, lam, m["dbar"]), pick(m, k, 0.5)
    fixed = (m["n"] * m["ybar"] + 1) / (m["n"] + 2)
    cmp_ = pd.concat([compare(m, shrink, combo, "PRIMARY: tuned shrink_k vs tuned combo"),
                      compare(m, fixed.to_numpy(), combo, "shrink_fixed vs tuned combo"),
                      compare(m, m["ybar"].to_numpy(), combo, "sample_mean vs tuned combo"),
                      compare(m, m["ybar"].to_numpy(), shrink, "sample_mean vs tuned shrink_k")], ignore_index=True)
    val = validity(est, diag, sched, K)
    return {"comparisons": cmp_, "diagnostics": diagnostics(m), "validity": val,
            "status": status(cmp_[cmp_["comparison"].str.startswith("PRIMARY")], val),
            "tuned": {"combo_effective_weight": lam, "shrink_k": k, "grid": list(W), "limits": LIMITS}}


def main() -> None:
    ap = argparse.ArgumentParser()
    for f in ("estimates", "diagnostics", "baselines", "out"):
        ap.add_argument("--" + f, required=True)
    a = ap.parse_args()
    r = analyse(*(pd.read_csv(p) for p in (a.estimates, a.diagnostics, a.baselines)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in ("comparisons", "diagnostics", "validity", "status"):
        r[k].to_csv(out / f"llm_dev_{k}.csv", index=False)
    (out / "llm_dev_tuned.json").write_text(json.dumps(r["tuned"], indent=1), encoding="utf-8")
    print(r["tuned"], r["comparisons"].to_string(), r["diagnostics"].to_string(), r["validity"].to_string(),
          r["status"].to_string(), sep="\n")


if __name__ == "__main__":
    main()
