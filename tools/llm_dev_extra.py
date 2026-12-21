"""Secondary and descriptive numbers for the MAIN LLM dev run. Written and committed before the run finished and before
any estimate of that run was read. The primary rule stays in analyze_llm_dev.py; nothing here can change it.

  python tools/llm_dev_extra.py DIR_WITH_RUN_OUTPUTS OUT.json     (aggregate numbers only)

Parts marked exploratory are not in PROTOCOL 7a: `calibrated`, `loo_tuned`, `real_profile_answers`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_llm_dev as A  # noqa: E402
from scr.estimators import tune_per_n  # noqa: E402
from scr.evaluate import price_sensitivity_flags, variance_components  # noqa: E402


def real_profile_mean(m: pd.DataFrame, s: pd.DataFrame) -> np.ndarray:
    """Mean LLM answer for the n real profiles. v1.7: read from `fbar_real` when the run wrote it. For older runs it
    is recovered as ybar + dbar - synthcorr_unclipped, which is exact only when every real-profile decision is valid;
    any cell with an invalid decision raises instead of silently corrupting the value."""
    if "fbar_real" in m and np.isfinite(m["fbar_real"].to_numpy(float)).all():
        return m["fbar_real"].to_numpy(float)
    est_inv = m["decision_invalid"].to_numpy() if "decision_invalid" in m else None
    if est_inv is None or (est_inv != 0).any():
        raise ValueError("fbar cannot be recovered: invalid real-profile decisions or no decision counts")
    A._exact(s.reset_index(), m[A.KEY], "synthcorr rows")
    un = m.set_index(A.KEY).index.map(s["est_unclipped"]).to_numpy(float)
    if not np.isfinite(un).all():
        raise ValueError("fbar cannot be recovered: non-finite synthcorr_unclipped")
    return m["ybar"].to_numpy(float) + m["dbar"].to_numpy(float) - un


def price_check_weight(m: pd.DataFrame, est: pd.DataFrame, w_by_n: dict, shrink: np.ndarray, rel: float = .25) -> pd.DataFrame:
    """Price sensitivity of the PRIMARY effective-weight combo (v1.7; the lambda-grid check was vacuous at lambda = 0).
    For each candidate source: the saved reweighted AI-only mean replaces dbar in (n ybar + w dbar_alt)/(n + w) with
    w held at the dev-tuned value; the primary contrast vs tuned shrinkage is recomputed and compared with A1 on
    the same reps (paired bootstrap of the difference). Same flag rule as PROTOCOL §2."""
    combo = A.pick(m, w_by_n, m["dbar"])
    base = A.compare(m, shrink, combo, "A1")
    rows = []
    srcs = sorted({x.split("@pw:", 1)[1] for x in est["method"].unique() if str(x).startswith("ai_only_B0@pw:")})
    if not srcs:
        raise ValueError("price check: no reweighted ai_only_B0@pw: rows")
    for src in srcs:
        alt = est[est["method"] == f"ai_only_B0@pw:{src}"]
        A._exact(alt, m[A.KEY], f"reweighted rows {src}")
        da = m.set_index(A.KEY).index.map(alt.set_index(A.KEY)["est"]).to_numpy(float)
        ca = A.pick(m, w_by_n, da)
        sc = A.compare(m, shrink, ca, src)
        dd = A.compare(m, combo, ca, "diff")          # SE(A1 combo) - SE(alt combo) = delta_alt - delta_A1
        for (_, a), (_, s_), (_, d_) in zip(base.iterrows(), sc.iterrows(), dd.iterrows()):
            flip = np.sign(a["delta"]) != np.sign(s_["delta"])
            big = bool((d_["lo"] > 0 or d_["hi"] < 0) and abs(d_["delta"]) > rel * abs(a["delta"]))
            rows.append({"n": int(a["n"]), "source": src, "w": w_by_n[int(a["n"])], "delta_A1": a["delta"],
                         "delta_reweighted": s_["delta"], "difference": d_["delta"], "diff_lo": d_["lo"], "diff_hi": d_["hi"],
                         "price_assumption_sensitive": bool(flip or big)})
    return pd.DataFrame(rows)


def by_n(m: pd.DataFrame, par: dict[int, float], anchor) -> np.ndarray:
    out = np.full(len(m), np.nan)
    for n, w in par.items():
        out = np.where(m["n"] == n, A.arm(m, w, anchor), out)
    return out


def loo_anchor(m: pd.DataFrame, calibrate: bool) -> np.ndarray:
    """Other-product information only: mean truth of the other products, or dbar minus its mean error on them."""
    t = m.groupby("item")["truth"].first()
    if not calibrate:
        return m["item"].map({j: t.drop(j).mean() for j in t.index}).to_numpy()
    e = (m["dbar"] - m["truth"]).groupby([m["n"], m["item"]]).mean()
    b = [e[n].drop(j).mean() for n, j in zip(m["n"], m["item"])]
    return np.clip(m["dbar"] - b, 0, 1).to_numpy()


def loo_tuned(m: pd.DataFrame, anchor) -> np.ndarray:
    """Weight for product j chosen on the other products (descriptive)."""
    a = pd.Series(np.broadcast_to(anchor, len(m)), index=m.index)
    out = np.full(len(m), np.nan)
    for j in m["item"].unique():
        o = m["item"] != j
        par = A.tune(m[o], a[o])
        k = (~o).to_numpy()
        out[k] = by_n(m[~o], par, a[~o])
    return out


def extra(est: pd.DataFrame, diag: pd.DataFrame, base: pd.DataFrame, est2: pd.DataFrame) -> dict:
    r, m = A.analyse(est, diag, base), None
    m = A.build(est, base)
    y, t = m["ybar"].to_numpy(), m["truth"].to_numpy()
    combo = by_n(m, r["tuned"]["combo_effective_weight"], m["dbar"])
    shrink = by_n(m, r["tuned"]["shrink_k"], 0.5)
    arms = {"sample_mean": y, "shrink_fixed": ((m["n"] * y + 1) / (m["n"] + 2)).to_numpy(), "shrink_tuned": shrink,
            "combo_tuned": combo, "ai_only": m["dbar"].to_numpy()}
    s = est[est["method"] == "synthcorr_B0"].set_index(A.KEY)
    arms["synthcorr"] = m.set_index(A.KEY).index.map(s["est"]).to_numpy(float)
    cal, oth = loo_anchor(m, True), loo_anchor(m, False)
    cal_par, oth_par = A.tune(m, cal), A.tune(m, oth)
    arms["calibrated_llm"], arms["other_products"] = by_n(m, cal_par, cal), by_n(m, oth_par, oth)
    arms["loo_combo"], arms["loo_shrink"] = loo_tuned(m, m["dbar"]), loo_tuned(m, 0.5)
    mse = {k: {int(n): float(np.mean((v - t)[m["n"] == n] ** 2)) for n in sorted(m["n"].unique())} for k, v in arms.items()}
    cmp_ = pd.concat([A.compare(m, y, arms["ai_only"], "sample_mean vs ai_only"),
                      A.compare(m, shrink, arms["ai_only"], "tuned shrink vs ai_only"),
                      A.compare(m, y, arms["synthcorr"], "sample_mean vs synthcorr"),
                      A.compare(m, arms["other_products"], arms["calibrated_llm"], "EXPLORATORY other-product prior vs calibrated LLM"),
                      A.compare(m, arms["loo_shrink"], arms["loo_combo"], "EXPLORATORY leave-one-product-out tuning: shrink vs combo")],
                     ignore_index=True) if np.isfinite(arms["synthcorr"]).all() else None
    lam = est[est["method"].str.fullmatch(r"combo_B0_l[0-9.]+")]
    lock = tune_per_n(lam, "param")
    le = lam[np.isclose(lam["param"], lam["n"].map(lock))].set_index(A.KEY)["est"]
    lam_cmp = A.compare(m, shrink, m.set_index(A.KEY).index.map(le).to_numpy(float), "lambda grid: tuned shrink vs tuned combo")
    ps = price_sensitivity_flags(pd.concat([base, est], ignore_index=True), lock, "main_dev")   # lambda grid (kept)
    psw = price_check_weight(m, est, r["tuned"]["combo_effective_weight"], shrink)               # v1.7: primary weight
    m = m.assign(fbar=real_profile_mean(m.assign(decision_invalid=m.set_index(A.KEY).index.map(
                     est[est["method"] == "ai_only_B0"].set_index(A.KEY)["decision_invalid"]).to_numpy()), s),
                 d_primary=(shrink - t) ** 2 - (combo - t) ** 2)
    per = m.groupby(["n", "item"]).agg(truth=("truth", "first"), dbar=("dbar", "mean"), dbar_sd=("dbar", "std"),
                                       fbar=("fbar", "mean"), d_primary=("d_primary", "mean")).reset_index()
    vc = variance_components(est2[est2["method"] == "ai_only_B0"]).groupby("n")[["var_generation", "var_sampling"]].mean().reset_index()
    dv = diag.groupby("n")[["valid_profiles", "K_used", "unique_used", "mean_attempts", "entropy_real", "entropy_synth",
                            "synth_pairwise_overlap"]].mean().reset_index()
    rec = lambda f: json.loads(f.round(6).to_json(orient="records"))
    return {"tuned": r["tuned"], "comparisons": rec(r["comparisons"]), "diagnostics": rec(r["diagnostics"]), "validity": rec(r["validity"]),
            "mse": mse, "secondary": rec(cmp_) if cmp_ is not None else "synthcorr not finite", "lambda_locked": lock, "lambda_grid": rec(lam_cmp),
            "price": rec(ps), "price_primary_weight": rec(psw), "per_product": rec(per), "variance_gens2": rec(vc), "diversity": rec(dv),
            "weights": {"calibrated_llm": cal_par, "other_products": oth_par}, "rows": {"est": len(est), "base": len(base)}}


def main() -> None:
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    rd = lambda f: pd.read_csv(d / f)
    r = extra(rd("dev_main_llm_estimates.csv"), rd("dev_main_llm_diagnostics.csv"), rd("dev_main_baselines.csv"), rd("dev_gens2_llm_estimates.csv"))
    out.write_text(json.dumps(r), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
