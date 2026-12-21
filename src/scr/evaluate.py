"""Evaluation with schedule validation.

Δ = SE(baseline) − SE(method); positive = improvement. Scope key: (model, branch, gen, n, rep, item).
Before aggregation, check that each scheduled (method, scope) row
occurs exactly once and has a matching baseline row with the same
(n, rep, item), truth and sample_hash. Check that estimates are finite.
Report non-finite rows as failures for each method instead of silently
omitting them from the means.
Average generations within each repetition, then repetitions within
each product. Give products equal weight.

The primary rep-block bootstrap resamples whole paired repetitions
jointly across products to estimate conditional Monte Carlo variability.
The product bootstrap and LOPO are descriptive only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PAIR = ["n", "rep", "item"]
SCOPE = ["method", "model", "branch", "gen"] + PAIR


class ScheduleError(ValueError):
    pass


def _fill_scope(res: pd.DataFrame) -> pd.DataFrame:
    r = res.copy()
    for c, v in (("model", "none"), ("branch", "none"), ("gen", 0)):
        if c not in r:
            r[c] = v
    return r


def validate(res: pd.DataFrame, baseline: str = "sample_mean", schedule: pd.DataFrame | None = None) -> dict:
    r = _fill_scope(res)
    dup = r.duplicated(SCOPE)
    if dup.any():
        raise ScheduleError(f"{int(dup.sum())} duplicated scope rows (double counting)")
    if schedule is not None:
        have = set(map(tuple, r[SCOPE].astype(str).to_numpy()))
        want = set(map(tuple, _fill_scope(schedule)[SCOPE].astype(str).to_numpy()))
        if want - have:
            raise ScheduleError(f"{len(want - have)} scheduled rows missing, e.g. {sorted(want - have)[:2]}")
        if have - want:
            raise ScheduleError(f"{len(have - want)} unscheduled rows present")
    base = r[r["method"] == baseline]
    if base.duplicated(PAIR).any():
        raise ScheduleError("baseline duplicated per (n, rep, item)")
    b = base.set_index(PAIR)
    keys = pd.MultiIndex.from_frame(r[PAIR])
    miss = ~keys.isin(b.index)
    if miss.any():
        raise ScheduleError(f"{int(miss.sum())} rows without a baseline pair")
    bt = b.loc[keys, "truth"].to_numpy()
    if not np.allclose(bt, r["truth"].to_numpy(), equal_nan=False):
        raise ScheduleError("truth differs between a method and its baseline pair")
    if "sample_hash" in r and r["sample_hash"].notna().all():
        if (b.loc[keys, "sample_hash"].to_numpy() != r["sample_hash"].to_numpy()).any():
            raise ScheduleError("real sample differs between a method and its baseline pair")
    if not np.isfinite(b["est"]).all():
        raise ScheduleError("baseline has non-finite estimates")
    fail = r[~np.isfinite(r["est"].astype(float))]
    return {"rows": int(len(r)), "failures_by_method": fail.groupby("method").size().to_dict()}


def paired_diff(res: pd.DataFrame, baseline: str = "sample_mean", schedule: pd.DataFrame | None = None
                ) -> tuple[pd.DataFrame, dict]:
    rep = validate(res, baseline, schedule)
    r = _fill_scope(res)
    r = r[np.isfinite(r["est"].astype(float))].copy()
    r["err"] = r["est"] - r["truth"]
    r["se"] = r["err"] ** 2
    r["ae"] = r["err"].abs()
    base = r[r["method"] == baseline].set_index(PAIR)["se"].rename("se_base")
    r = r.join(base, on=PAIR)
    r["d_se"] = r["se_base"] - r["se"]
    # Average generations within each repetition first.
    g = r.groupby(["method", "model", "branch"] + PAIR, as_index=False)[["est", "err", "se", "ae", "d_se"]].mean()
    return g, rep


def summarize(res: pd.DataFrame, baseline: str = "sample_mean", n_boot: int = 2000, seed: int = 0,
              schedule: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    d, rep = paired_diff(res, baseline, schedule)
    keys = ["method", "model", "branch", "n"]
    per = (d.groupby(keys + ["item"]).agg(reps=("rep", "nunique"), mse=("se", "mean"), mae=("ae", "mean"),
                                          bias=("err", "mean"), d_se=("d_se", "mean"), d_se_sd=("d_se", "std"))
           .reset_index())
    per["d_se_se_within"] = per["d_se_sd"] / np.sqrt(per["reps"])
    rng = np.random.default_rng(seed)
    rows = []
    for k, g in per.groupby(keys):
        v = g["d_se"].to_numpy()
        J = len(v)
        sub = d[(d[keys] == pd.Series(k, index=keys)).all(axis=1)]
        mat = sub.pivot_table(index="rep", columns="item", values="d_se")     # reps x products
        R = len(mat)
        rb = np.array([mat.iloc[rng.integers(0, R, R)].mean(axis=0).mean() for _ in range(n_boot)]) if R > 1 else np.array([v.mean()])
        pb = v[rng.integers(0, J, (n_boot, J))].mean(axis=1) if J > 1 else np.array([v.mean()])
        lopo = np.array([np.delete(v, j).mean() for j in range(J)]) if J > 1 else v
        rows.append(dict(zip(keys, k), products=J, reps=R, mse=g["mse"].mean(), mae=g["mae"].mean(),
                         bias=g["bias"].mean(), d_se=v.mean(),
                         repblock_lo=np.quantile(rb, .025), repblock_hi=np.quantile(rb, .975),
                         prodboot_lo_descr=np.quantile(pb, .025), prodboot_hi_descr=np.quantile(pb, .975),
                         lopo_min_descr=lopo.min(), lopo_max_descr=lopo.max(),
                         share_products_improved=float((v > 0).mean()),
                         failures=int(rep["failures_by_method"].get(k[0], 0))))
    return pd.DataFrame(rows), per, rep


def variance_components(gen_reps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (n, item), g in gen_reps.groupby(["n", "item"]):
        G = g.groupby("rep")["gen"].nunique().min()
        if G < 2:
            continue
        within = g.groupby("rep")["est"].var(ddof=1).mean()
        between = g.groupby("rep")["est"].mean().var(ddof=1)
        rows.append({"n": n, "item": item, "var_generation": within, "var_sampling": max(between - within / G, 0.0)})
    return pd.DataFrame(rows)


# Pre-specified price sensitivity (PROTOCOL §2 v1.3).
# Main runs only, with locked lambda and a paired rep-block CI.
MAIN_RUN_LABELS = ("main_dev", "main_test")


def price_sensitivity_flags(res: pd.DataFrame, locked_lambda: dict[int, float], run_label: str,
                            baseline: str = "sample_mean", n_boot: int = 2000, seed: int = 0,
                            rel: float = 0.25) -> pd.DataFrame:
    """For each n and each candidate source: mean Δ (baseline SE − method SE; equal weight over products of
    rep-means) under A1 and under the reweighted distribution, their difference, and a PAIRED rep-block
    bootstrap 95% interval (the same resampled reps for both arms). `price_assumption_sensitive` = sign of
    mean Δ differs, OR the interval excludes 0 and |difference| > rel·|mean Δ under A1|.

    Refused for the pilot or any non-main run (no pilot inference). `combo` uses the LOCKED λ per n from the
    dev tuning record (never re-tuned here); every n in the results must have a locked λ."""
    if run_label not in MAIN_RUN_LABELS:
        raise ValueError(f"price sensitivity is computed on main runs only {MAIN_RUN_LABELS}, not {run_label!r}")
    d, _ = paired_diff(res, baseline)
    ns = sorted(int(n) for n in d["n"].unique())
    missing = [n for n in ns if n not in locked_lambda]
    if missing:
        raise ValueError(f"no locked lambda for n = {missing}")
    srcs = sorted({m.split("@pw:", 1)[1] for m in d["method"].unique() if "@pw:" in m})
    rng = np.random.default_rng(seed)
    rows = []
    for n in ns:
        dn = d[d["n"] == n]
        for src in srcs:
            for fam, prim in (("ai_only", "ai_only_B0"), ("combo", f"combo_B0_l{locked_lambda[n]:g}")):
                mp = dn[dn["method"] == prim].pivot_table(index="rep", columns="item", values="d_se")
                ms = dn[dn["method"] == f"{prim}@pw:{src}"].pivot_table(index="rep", columns="item", values="d_se")
                reps, items = mp.index.intersection(ms.index), mp.columns.intersection(ms.columns)
                if len(reps) == 0 or len(items) == 0:
                    rows.append({"n": n, "source": src, "family": fam, "method": prim, "error": "no paired rows"})
                    continue
                A, S = mp.loc[reps, items].to_numpy(), ms.loc[reps, items].to_numpy()
                stat = lambda idx: (np.nanmean(np.nanmean(A[idx], axis=0)), np.nanmean(np.nanmean(S[idx], axis=0)))
                a, s_ = stat(np.arange(len(reps)))
                boots = np.array([np.subtract(*stat(rng.integers(0, len(reps), len(reps)))[::-1]) for _ in range(n_boot)])
                lo, hi = np.quantile(boots, [.025, .975])
                diff = s_ - a
                sign_flip = np.sign(a) != np.sign(s_)
                big = bool((lo > 0 or hi < 0) and abs(diff) > rel * abs(a))
                rows.append({"n": n, "source": src, "family": fam, "method": prim, "locked_lambda": locked_lambda[n] if fam == "combo" else None,
                             "reps_paired": int(len(reps)), "products": int(len(items)),
                             "mean_delta_A1": a, "mean_delta_reweighted": s_, "difference": diff,
                             "diff_ci_lo": lo, "diff_ci_hi": hi, "sign_flip": bool(sign_flip),
                             "ci_excludes_0_and_gt_rel": big, "price_assumption_sensitive": bool(sign_flip or big),
                             "run_label": run_label})
    return pd.DataFrame(rows)
