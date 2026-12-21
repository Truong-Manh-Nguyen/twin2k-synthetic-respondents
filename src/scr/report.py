"""Tables and figures from SUMMARY outputs (evaluate.summarize). P5 preparation.

Works on any results frame; the caller labels mock or fixture runs (the label is printed on every figure).
Static PNGs for the manuscript: one hue per panel (small multiples), grey zero line, no dual axes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

INK, INK2, GRID, SERIES = "#191919", "#666666", "#e6e6e6", "#257de0"


def table_overall(overall: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    cols = ["method", "model", "branch", "n", "products", "reps", "mse", "bias", "d_se", "repblock_lo", "repblock_hi",
            "share_products_improved", "failures"]
    t = overall[[c for c in cols if c in overall]].sort_values(["model", "branch", "method", "n"])
    return t.round(digits)


def table_by_product(per: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    cols = ["method", "model", "branch", "n", "item", "reps", "mse", "bias", "d_se", "d_se_se_within"]
    return per[[c for c in cols if c in per]].sort_values(["method", "n", "item"]).round(digits)


def failure_log(validation: dict, diag: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = [{"kind": "nonfinite_estimate", "method": m, "count": int(c)}
            for m, c in validation.get("failures_by_method", {}).items()]
    if diag is not None and len(diag):
        rows += [{"kind": "invalid_profiles", "method": "profile_stage", "count": int((diag["K"] - diag["valid_profiles"]).sum())},
                 {"kind": "copies_excluded", "method": "profile_stage", "count": int(diag["copies_excluded"].sum())}]
    return pd.DataFrame(rows, columns=["kind", "method", "count"])


def sensitivity(runs: dict[str, pd.DataFrame], methods: list[str]) -> pd.DataFrame:
    """Side-by-side d_se of the same methods under named settings (e.g. price_probs uniform vs empirical_dev)."""
    parts = [o[o["method"].isin(methods)][["method", "n", "d_se"]].rename(columns={"d_se": f"d_se[{k}]"}).set_index(["method", "n"])
             for k, o in runs.items()]
    return pd.concat(parts, axis=1).reset_index()


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0, color=INK2, lw=1)


def fig_delta_by_n(overall: pd.DataFrame, methods: list[str], path: str | Path, label: str, ncol: int = 3):
    """Small multiples: one panel per method; Δ = SE(sample mean) − SE(method), rep-block 95% interval."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = [m for m in methods if m in set(overall["method"])]
    nrow = int(np.ceil(len(ms) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.4 * nrow), sharey=True, squeeze=False, dpi=200)
    ns = sorted(overall["n"].unique())
    pos = {n: i for i, n in enumerate(ns)}
    for ax, m in zip(axs.flat, ms):
        g = overall[overall["method"] == m].sort_values("n")
        x = g["n"].map(pos).to_numpy()
        ax.errorbar(x, g["d_se"], yerr=[g["d_se"] - g["repblock_lo"], g["repblock_hi"] - g["d_se"]], fmt="o-",
                    color=SERIES, ms=5, lw=2, capsize=0, elinewidth=1.5)
        ax.set_title(m, fontsize=9, color=INK, loc="left")
        ax.set_xticks(range(len(ns)), [str(n) for n in ns])
        _style(ax)
    for ax in list(axs.flat)[len(ms):]:
        ax.set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("Δ squared error\n(> 0 = better than sample mean)", fontsize=8, color=INK2)
    for ax in axs[-1, :]:
        ax.set_xlabel("n real respondents", fontsize=8, color=INK2)
    fig.suptitle(f"Paired improvement over the sample mean (rep-block 95% interval) — {label}", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def fig_per_product(per: pd.DataFrame, method: str, path: str | Path, label: str):
    """Dot plot per product (rows) for each n (panels): rep-mean Δ ± within-product SE. Descriptive."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = per[per["method"] == method]
    ns = sorted(g["n"].unique())
    items = sorted(g["item"].unique())
    from matplotlib.ticker import MaxNLocator
    fig, axs = plt.subplots(1, len(ns), figsize=(max(3.0 * len(ns), 7), 0.3 * len(items) + 1.6), sharey=True, sharex=True,
                            squeeze=False, dpi=200)
    for ax, n in zip(axs.flat, ns):
        h = g[g["n"] == n].set_index("item").reindex(items)
        y = np.arange(len(items))
        ax.errorbar(h["d_se"], y, xerr=h["d_se_se_within"].fillna(0), fmt="o", color=SERIES, ms=4, elinewidth=1.5, capsize=0)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_title(f"n = {n}", fontsize=9, color=INK, loc="left")
        ax.set_yticks(y, [f"A4 #{i}" for i in items])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=7)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel("Δ squared error (> 0 = better)", fontsize=8, color=INK2)
    axs[0, 0].invert_yaxis()
    fig.suptitle(f"{method}: Δ squared error by product (± within-product SE; descriptive)\n{label}", fontsize=9,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def write_all(res: pd.DataFrame, out: str | Path, label: str, focus: list[str], diag: pd.DataFrame | None = None,
              per_product_method: str | None = None) -> dict:
    from .evaluate import summarize
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    overall, per, val = summarize(res)
    table_overall(overall).to_csv(out / "table_overall.csv", index=False)
    table_by_product(per).to_csv(out / "table_by_product.csv", index=False)
    failure_log(val, diag).to_csv(out / "failure_log.csv", index=False)
    f1 = fig_delta_by_n(overall, focus, out / "fig_delta_by_n.png", label)
    f2 = fig_per_product(per, per_product_method or focus[0], out / "fig_per_product.png", label)
    return {"tables": 3, "figures": [str(f1), str(f2)], "label": label}
