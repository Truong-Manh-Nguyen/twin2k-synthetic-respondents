"""Pre-specified test-stage analysis (PROTOCOL v1.7 §7c).

The analysis makes no model calls and uses only weights tuned
and frozen on development data.

  python tools/analyze_llm.py --dev DEV_DIR --test TEST_DIR --lock split_lock.json --frozen dev_tuning_v17.json \
      --config configs/experiment_v1.yaml --out OUT_DIR
  (dev tuning only, before the freeze:  python tools/analyze_llm.py --dev DEV_DIR --lock ... --write-frozen OUT.json)

DEV_DIR:  dev_main_llm_estimates.csv, dev_main_llm_diagnostics.csv, dev_main_baselines.csv, dev_v17_baselines.csv
TEST_DIR: test_main_llm_estimates.csv, test_main_llm_diagnostics.csv, test_main_baselines.csv
          (test_gens2_llm_estimates.csv optional, descriptive)

Hypotheses (Δ = SE(reference) − SE(arm); positive = arm better; decision rule of §7a item 4; technical failure first):
  H1 (primary)   tuned shrink_k  vs tuned combo (effective weight w)
  H2a (secondary) tuned shrink_k vs dev-calibrated LLM: anchor clip(dbar − b_n, 0, 1), b_n = mean dev-product bias at n
  H2b (secondary) tuned shrink_k vs PPI-type correction: clip(ybar + λ (dbar − fbar_real), 0, 1), λ tuned on dev
  H3 (secondary)  tuned dev-prior shrinkage vs tuned XGBoost-prior shrinkage (both use dev answers; no LLM)
Descriptive: logit prior, sample mean comparisons, constant-0.5 anchor at the combo weight, price check of the
primary weight, AI-only diagnostics, per-product table. Weights on test come from dev, so test intervals do not
carry selection uncertainty from the test data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analyze_llm_dev as A  # noqa: E402
import llm_dev_extra as X  # noqa: E402
from scr.estimators import tune_per_n  # noqa: E402

PPI_GRID = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)   # fixed before any tuning on real dev data
ML_KINDS = ("xgb", "logit", "devprior")       # baseline method prefixes: <kind>prior_k<k>, devprior_k<k>


def _prefix(kind: str) -> str:
    return "devprior_k" if kind == "devprior" else f"{kind}prior_k"


def ppi_fallback(m: pd.DataFrame, fbar: np.ndarray) -> np.ndarray:
    """Pre-specified PPI fallback cells: a flagged K_valid = 0 cell, or no valid real-profile decision (n_real_valid = 0).
    Any other non-finite input raises."""
    d = m["dbar"].to_numpy(float)
    fb_d = m["fallback"].to_numpy(bool) & (m["K_valid"].to_numpy() == 0)
    fb_f = (m["n_real_valid"].to_numpy() == 0) if "n_real_valid" in m else np.zeros(len(m), bool)
    if (~np.isfinite(d) & ~fb_d).any() or (~np.isfinite(fbar) & ~fb_f).any():
        raise ValueError("PPI arm: non-finite synthetic or real-profile mean outside a flagged fallback cell")
    return fb_d | fb_f | ~np.isfinite(d) | ~np.isfinite(fbar)


def ppi(m: pd.DataFrame, lam: float, fbar: np.ndarray) -> np.ndarray:
    fb = ppi_fallback(m, fbar)
    y, d = m["ybar"].to_numpy(float), m["dbar"].to_numpy(float)
    return np.where(fb, y, np.clip(y + lam * (np.where(fb, 0, d) - np.where(fb, 0, fbar)), 0, 1))


def tune_ppi(m: pd.DataFrame, fbar: np.ndarray) -> dict[int, float]:
    r = pd.concat([m[A.KEY + ["truth"]].assign(est=ppi(m, lam, fbar), param=lam) for lam in PPI_GRID])
    return tune_per_n(r, "param")


def _need(m: pd.DataFrame, par: dict, what: str) -> None:
    miss = sorted(set(int(n) for n in m["n"].unique()) - set(int(n) for n in par))
    if miss:
        raise ValueError(f"no {what} for n = {miss}")


def pick_ppi(m: pd.DataFrame, par: dict[int, float], fbar: np.ndarray) -> np.ndarray:
    _need(m, par, "PPI lambda")
    out = np.full(len(m), np.nan)
    for n, lam in par.items():
        out = np.where(m["n"].to_numpy() == int(n), ppi(m, float(lam), fbar), out)
    return out


def dev_bias(m: pd.DataFrame) -> dict[int, float]:
    """b_n = equal-weight mean over dev products of (mean dbar - truth), finite cells only."""
    g = m[np.isfinite(m["dbar"])].groupby(["n", "item"]).agg(d=("dbar", "mean"), t=("truth", "first"))
    return {int(n): float((x["d"] - x["t"]).mean()) for n, x in g.groupby(level=0)}


def calibrated_anchor(m: pd.DataFrame, b: dict[int, float]) -> np.ndarray:
    _need(m, b, "calibration bias")
    return np.clip(m["dbar"].to_numpy(float) - m["n"].map(b).to_numpy(float), 0, 1)


def ml_rows(base: pd.DataFrame, kind: str) -> pd.DataFrame:
    r = base[base["method"].astype(str).str.startswith(_prefix(kind))].copy()
    if r.empty:
        raise ValueError(f"no {kind} prior rows in the baselines")
    return r


def check_ml_rows(base: pd.DataFrame, kind: str, m: pd.DataFrame) -> pd.DataFrame:
    """Every k of the grid present exactly once per cell, finite, same truth and real sample as the main rows."""
    r = ml_rows(base, kind)
    ref = m.set_index(A.KEY)
    for k in A.W:
        rk = r[np.isclose(r["param"].astype(float), k)]
        A._exact(rk, m[A.KEY], f"{kind} prior rows, k = {k:g}")
        x = rk.set_index(A.KEY).reindex(ref.index)
        if not np.isfinite(x[["est", "truth"]].to_numpy(float)).all():
            raise ValueError(f"non-finite {kind} prior row (k = {k:g})")
        if not np.allclose(x["truth"], ref["truth"]) or (x["sample_hash"] != ref["sample_hash"]).any():
            raise ValueError(f"{kind} prior rows: truth or real sample differs from the main rows")
    if set(np.round(r["param"].astype(float), 9)) != set(A.W):
        raise ValueError(f"{kind} prior rows: k values off the grid")
    return r


def tune_ml(dev_base: pd.DataFrame, kind: str, m: pd.DataFrame) -> dict[int, float]:
    return tune_per_n(check_ml_rows(dev_base, kind, m), "param")


def pick_ml(m: pd.DataFrame, base: pd.DataFrame, kind: str, par: dict[int, float]) -> np.ndarray:
    _need(m, par, f"{kind} k")
    r = check_ml_rows(base, kind, m)
    r = r[np.isclose(r["param"].astype(float), r["n"].map(par).astype(float))]
    A._exact(r, m[A.KEY], f"{kind} prior rows")
    v = m.set_index(A.KEY).index.map(r.set_index(A.KEY)["est"]).to_numpy(float)
    if not np.isfinite(v).all():
        raise ValueError(f"non-finite {kind} prior estimate")
    return v


def _same_samples(a: pd.DataFrame, b: pd.DataFrame, what: str) -> None:
    x = a[a["method"] == "sample_mean"].set_index(A.KEY)[["est", "sample_hash"]]
    y = b[b["method"] == "sample_mean"].set_index(A.KEY)[["est", "sample_hash"]].reindex(x.index)
    if y.isna().any().any() or (x["sample_hash"] != y["sample_hash"]).any() or not np.allclose(x["est"], y["est"]):
        raise ValueError(f"{what}: real samples differ between baseline files")


def lock_items(lock: dict) -> tuple[list[int], list[int]]:
    dv, te = [int(j) for j in lock["products"]["dev_products"]], [int(j) for j in lock["products"]["test_products"]]
    if set(dv) & set(te) or len(dv) != 10 or len(te) != 10:
        raise ValueError("lock products: dev and test must be two disjoint sets of 10")
    return dv, te


def tune_on_dev(dev: dict, cfg: dict, items: list[int]) -> dict:
    d = cfg["design"]
    sched = A.schedule(d["ns"], d["reps"], items)
    m = A.build(dev["est"], dev["base"], sched)
    _same_samples(dev["base"], dev["v17"], "dev")
    s = dev["est"][dev["est"]["method"] == "synthcorr_B0"].set_index(A.KEY)
    inv = dev["est"][dev["est"]["method"] == "ai_only_B0"].set_index(A.KEY)["decision_invalid"]
    fbar = X.real_profile_mean(m.assign(decision_invalid=m.set_index(A.KEY).index.map(inv).to_numpy()), s)
    cal_loo = X.loo_anchor(m, True)               # bias from the other dev products, excluding the current product's truth
    par = {"combo_w": A.tune(m, m["dbar"]), "shrink_k": A.tune(m, 0.5), "calibrated_w": A.tune(m, cal_loo),
           "calibration_bias": dev_bias(m), "ppi_lambda": tune_ppi(m, fbar)}
    for kind in ML_KINDS:
        par[f"{kind}_k"] = tune_ml(dev["v17"], kind, m)
    dev_mse = {"combo": A.pick(m, par["combo_w"], m["dbar"]), "shrink_k": A.pick(m, par["shrink_k"], 0.5),
               "calibrated_loo": A.pick(m, par["calibrated_w"], cal_loo), "ppi": pick_ppi(m, par["ppi_lambda"], fbar),
               **{f"{k}_prior": pick_ml(m, dev["v17"], k, par[f"{k}_k"]) for k in ML_KINDS},
               "sample_mean": m["ybar"].to_numpy(float)}
    t = m["truth"].to_numpy(float)
    mse = {k: {int(n): float(np.mean(((v - t) ** 2)[m["n"] == n])) for n in sorted(m["n"].unique())} for k, v in dev_mse.items()}
    return {"params": par, "dev_mse_in_sample": mse}


def evaluate_test(test: dict, cfg: dict, par: dict, items: list[int]) -> dict:
    d = cfg["design"]
    sched = A.schedule(d["ns"], d["reps"], items)
    m = A.build(test["est"], test["base"], sched)
    if "fbar_real" not in m or "n_real_valid" not in m:
        raise ValueError("test run must carry fbar_real and n_real_valid (v1.7 pipeline)")
    fbar = m["fbar_real"].to_numpy(float)
    real_fb = (m.assign(f=ppi_fallback(m, fbar) & (m["n_real_valid"] == 0)).groupby("n")["f"].mean())
    y, t = m["ybar"].to_numpy(float), m["truth"].to_numpy(float)
    arms = {"sample_mean": y, "shrink_fixed": (m["n"] * m["ybar"] + 1).to_numpy(float) / (m["n"] + 2).to_numpy(float),
            "shrink_k": A.pick(m, par["shrink_k"], 0.5), "combo": A.pick(m, par["combo_w"], m["dbar"]),
            "half_at_combo_w": A.pick(m, par["combo_w"], 0.5),
            "calibrated": A.pick(m, par["calibrated_w"], calibrated_anchor(m, par["calibration_bias"])),
            "ppi": pick_ppi(m, par["ppi_lambda"], fbar), "ai_only": m["dbar"].to_numpy(float),
            **{f"{k}_prior": pick_ml(m, test["base"], k, par[f"{k}_k"]) for k in ML_KINDS}}
    C = lambda ref, new, lab: A.compare(m, arms[ref], arms[new], lab)
    hyp = pd.concat([C("shrink_k", "combo", "H1 PRIMARY: tuned shrink_k vs tuned combo"),
                     C("shrink_k", "calibrated", "H2a: tuned shrink_k vs dev-calibrated LLM"),
                     C("shrink_k", "ppi", "H2b: tuned shrink_k vs PPI-type correction"),
                     C("devprior_prior", "xgb_prior", "H3: tuned dev-prior vs tuned XGBoost prior")], ignore_index=True)
    fin = lambda a: np.isfinite(arms[a]).all()
    desc = [C("sample_mean", a, f"sample_mean vs {a}") for a in arms if a != "sample_mean" and fin(a)]
    desc += [C("half_at_combo_w", "combo", "constant 0.5 vs combo, same w"),
             C("devprior_prior", "logit_prior", "tuned dev-prior vs tuned logit prior"),
             C("shrink_k", "xgb_prior", "tuned shrink_k vs tuned XGBoost prior"),
             C("shrink_k", "devprior_prior", "tuned shrink_k vs tuned dev-prior")]
    val = A.validity(test["est"], test["diag"], sched, d["K"])
    st = []
    for h, g in hyp.groupby("comparison", sort=False):
        llm = not h.startswith("H3")
        for _, r in g.iterrows():
            ok = bool(val.set_index("n").loc[int(r["n"]), "technically_valid"]) if llm else True
            if h.startswith("H2b") and real_fb.get(int(r["n"]), 0) > 0:
                ok = False                          # PPI needs the real-profile answers: any fallback fails that n
            st.append({"hypothesis": h, "n": int(r["n"]), "outcome": "technical failure" if not ok else
                       ("better by rule" if r["better_by_rule"] else "no demonstrated gain")})
    mse = {k: {int(n): float(np.mean(((v - t) ** 2)[m["n"] == n])) for n in sorted(m["n"].unique())} for k, v in arms.items() if fin(k)}
    per = m.assign(**{f"se_{k}": (v - t) ** 2 for k, v in arms.items() if fin(k)}).groupby(["n", "item"]).agg(
        truth=("truth", "first"), dbar=("dbar", "mean"), fbar=("fbar_real", "mean"),
        **{f"mse_{k}": (f"se_{k}", "mean") for k in arms if fin(k)}).reset_index()
    out = {"hypotheses": hyp, "status": pd.DataFrame(st), "descriptive": pd.concat(desc, ignore_index=True),
           "validity": val, "diagnostics": A.diagnostics(m), "mse": mse, "per_product": per,
           "price_primary_weight": X.price_check_weight(m, test["est"], par["combo_w"], arms["shrink_k"])}
    if test.get("gens2") is not None:
        from scr.evaluate import variance_components
        g2 = test["gens2"]
        a2 = g2[g2["method"] == "ai_only_B0"]
        exp = {(n, r, gg, j) for n in (5, 20) for r in range(10) for gg in (0, 1) for j in items}
        if a2.duplicated(["n", "rep", "gen", "item"]).any() or set(map(tuple, a2[["n", "rep", "gen", "item"]].astype(int).to_numpy())) != exp:
            raise ValueError("gens2 sub-design does not cover n 5/20 x 10 reps x 2 gens x 10 products exactly")
        out["variance_gens2"] = variance_components(g2[g2["method"] == "ai_only_B0"]).groupby("n")[
            ["var_generation", "var_sampling"]].mean().reset_index()
    return out


def read_dev(dev_dir: Path) -> dict:
    rd = lambda p: pd.read_csv(p)
    return {"est": rd(dev_dir / "dev_main_llm_estimates.csv"), "diag": rd(dev_dir / "dev_main_llm_diagnostics.csv"),
            "base": rd(dev_dir / "dev_main_baselines.csv"), "v17": rd(dev_dir / "dev_v17_baselines.csv")}


def _canon(x):
    return json.loads(json.dumps(x, default=float))


def run(dev_dir: Path, test_dir: Path, cfg: dict, lock: dict, frozen: dict | None = None) -> dict:
    rd = lambda p: pd.read_csv(p)
    dv, te = lock_items(lock)
    dev = read_dev(dev_dir)
    test = {"est": rd(test_dir / "test_main_llm_estimates.csv"), "diag": rd(test_dir / "test_main_llm_diagnostics.csv"),
            "base": rd(test_dir / "test_main_baselines.csv")}
    g2 = test_dir / "test_gens2_llm_estimates.csv"
    test["gens2"] = rd(g2) if g2.exists() else None
    tuned = tune_on_dev(dev, cfg, dv)
    if frozen is not None and _canon(frozen["params"]) != _canon(tuned["params"]):
        raise ValueError("dev tuning differs from the frozen dev weights (dev_tuning_v17.json)")
    par = _canon(tuned["params"])
    par = {k: ({int(n): v for n, v in x.items()} if isinstance(x, dict) else x) for k, x in par.items()}
    return {"tuned": tuned, **evaluate_test(test, cfg, par, te)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test")
    ap.add_argument("--lock", required=True)
    ap.add_argument("--frozen", help="dev_tuning_v17.json written before the freeze")
    ap.add_argument("--write-frozen", help="dev only: write the frozen dev tuning record and stop")
    ap.add_argument("--config", default="configs/experiment_v1.yaml")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    lock = json.loads(Path(a.lock).read_text(encoding="utf-8"))
    if a.write_frozen:
        r = tune_on_dev(read_dev(Path(a.dev)), cfg, lock_items(lock)[0])
        Path(a.write_frozen).write_text(json.dumps(_canon(r), indent=1, sort_keys=True), encoding="utf-8")
        import hashlib
        print(json.dumps(_canon(r["params"])), "\nsha256", hashlib.sha256(Path(a.write_frozen).read_bytes()).hexdigest())
        return
    if not (a.test and a.out and a.frozen):
        ap.error("--test, --out and --frozen are required for the test analysis")
    r = run(Path(a.dev), Path(a.test), cfg, lock, json.loads(Path(a.frozen).read_text(encoding="utf-8")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    js = {"tuned": r["tuned"], "mse": r["mse"]}
    for k, v in r.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(out / f"test_{k}.csv", index=False)
            js[k] = json.loads(v.round(8).to_json(orient="records"))
    (out / "test_analysis.json").write_text(json.dumps(js, indent=1, default=float), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(json.dumps(r["tuned"]["params"], default=float))
    print(r["hypotheses"].to_string(), r["status"].to_string(), r["validity"].to_string(), sep="\n")


if __name__ == "__main__":
    main()
