"""Estimators of a product's purchase rate from n real answers, optionally plus K AI answers.

Estimand (primary, E1): the population purchase rate for a product averaged over the randomised
price assignment (price-marginal). The real-sample mean is unbiased for E1 under random price
assignment without knowing which price a person saw. AI respondents receive prices drawn from the
product's price-assignment grid. Per-person price-conditioned estimators (E2) are disabled
unless the displayed-price question is resolved (see docs/DATA_AUDIT.md).

All functions are pure. Randomness comes only from an explicitly supplied NumPy Generator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sample_mean(y: np.ndarray) -> float:
    y = np.asarray(y, float)
    return float(y.mean())


def beta_shrinkage(y: np.ndarray, m0: float, k: float) -> float:
    """Posterior mean under Beta(k*m0, k*(1-m0)) prior: (sum y + k m0) / (n + k)."""
    y = np.asarray(y, float)
    return float((y.sum() + k * m0) / (len(y) + k))


def parametric_generator(y: np.ndarray, K: int, rng: np.random.Generator, m0: float, k: float) -> float:
    """Simple statistical generator (technical control): theta ~ Beta posterior, K synthetic
    Bernoulli draws, pooled with the real n. Expected value equals beta_shrinkage pooled with the
    sample; it adds no information beyond the prior."""
    y = np.asarray(y, float)
    a, b = k * m0 + y.sum(), k * (1 - m0) + len(y) - y.sum()
    theta = rng.beta(a, b)
    ys = rng.random(K) < theta
    return float((y.sum() + ys.sum()) / (len(y) + K))


def bootstrap_augment(y: np.ndarray, K: int, rng: np.random.Generator) -> float:
    """Bootstrap to K rows as a technical control.

    E[est | sample] = sample mean. Resampling adds no new evidence.
    """
    y = np.asarray(y, float)
    return float(y[rng.integers(0, len(y), K)].mean())


def _valid(d) -> np.ndarray:
    d = np.asarray(d, float)
    return d[np.isfinite(d)]


def ai_only(d: np.ndarray) -> float:
    """Mean over valid AI decisions; NaN (counted as a failure) when K_valid == 0."""
    d = _valid(d)
    return float(d.mean()) if len(d) else float("nan")


def fixed_weight_combo(y: np.ndarray, d: np.ndarray, lam: float) -> tuple[float, bool]:
    """(sum y + lam * sum d_valid) / (n + lam * K_valid). Returns (estimate, fell_back).
    Pre-specified fallback: K_valid == 0 -> sample mean, flagged."""
    y = np.asarray(y, float)
    d = _valid(d)
    if len(d) == 0:
        return float(y.mean()), True
    return float((y.sum() + lam * d.sum()) / (len(y) + lam * len(d))), False


def synth_corrected(y: np.ndarray, f_real: np.ndarray, d_synth: np.ndarray) -> dict:
    """Exploratory synthetic-population correction.

    Compute mean(AI on synthetic profiles) + mean(y - AI on the real
    sample's own profiles), using real units with a valid AI answer.

    Standard PPI requires real unlabelled units. This estimator generates
    the 'unlabelled' set from the same n people and makes no claim to
    standard PPI validity.

    Return the unclipped estimate, clipped estimate and clipping flag.
    Return NaN if either component has no valid answers.
    """
    y = np.asarray(y, float)
    f = np.asarray(f_real, float)
    ok = np.isfinite(f)
    d = _valid(d_synth)
    if ok.sum() == 0 or len(d) == 0:
        return {"unclipped": float("nan"), "clipped": float("nan"), "clipped_flag": False}
    u = float(d.mean() + (y[ok] - f[ok]).mean())
    c = float(np.clip(u, 0, 1))
    return {"unclipped": u, "clipped": c, "clipped_flag": bool(c != u)}


def tune_per_n(dev_results: pd.DataFrame, param_col: str, baseline: str = "sample_mean") -> dict:
    """Choose one parameter value per n using development data only.

    Minimise paired MSE averaged over repetitions within each product,
    then equally across products. Resolve ties within 1e-12 deterministically
    by choosing the smaller parameter value.

    dev_results columns: method, n, rep, item, est, truth, <param_col>.
    """
    r = dev_results.copy()
    if "analysis" in r:                    # sensitivity rows never enter tuning (PROTOCOL §2, price sensitivity)
        r = r[r["analysis"].fillna("primary") == "primary"]
    r["se"] = (r["est"] - r["truth"]) ** 2
    out = {}
    for n, g in r.groupby("n"):
        score = g.groupby([param_col, "item"])["se"].mean().groupby(level=0).mean()
        best = score.min()
        out[int(n)] = float(min(v for v, s in score.items() if s <= best + 1e-12))
    return out


BASELINES = ("sample_mean", "shrink_fixed", "shrink_devprior", "param_gen", "bootstrap")
LLM_METHODS = ("ai_only", "combo_fixed", "synthcorr")


def price_weights(levels_idx: np.ndarray, p_draw: np.ndarray, p_alt: np.ndarray) -> np.ndarray:
    """Importance weights that move synthetic decisions drawn at price levels ~ p_draw to p_alt.
    Self-normalised use only. Outcome-free: both distributions are fixed before any outcome is seen."""
    p_draw, p_alt = np.asarray(p_draw, float), np.asarray(p_alt, float)
    return p_alt[levels_idx] / p_draw[levels_idx]


def reweighted_mean(d: np.ndarray, w: np.ndarray) -> float:
    d, w = np.asarray(d, float), np.asarray(w, float)
    ok = np.isfinite(d)
    return float((w[ok] * d[ok]).sum() / w[ok].sum()) if ok.any() and w[ok].sum() > 0 else float("nan")


def missing_alt_mass(levels_idx: np.ndarray, d: np.ndarray, p_alt: np.ndarray) -> float:
    """Probability mass of p_alt on levels with no valid synthetic decision (not represented by reweighting)."""
    seen = set(np.asarray(levels_idx)[np.isfinite(np.asarray(d, float))].tolist())
    return float(sum(p for i, p in enumerate(p_alt) if i not in seen))
