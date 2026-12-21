"""Pre-specified LLM dev analysis (PROTOCOL v1.5): software tests on made-up numbers."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_llm_dev as A  # noqa: E402


def _data(anchor_error: float, reps: int = 30, seed: int = 1):
    rng, rows = np.random.default_rng(seed), []
    theta = np.linspace(.1, .9, 10)
    for n in (3, 20):
        for rep in range(reps):
            for j, t in enumerate(theta):
                rows.append({"n": n, "rep": rep, "item": j, "truth": t, "sample_hash": n * 100 + rep,
                             "ybar": rng.binomial(n, t) / n, "dbar": np.clip(t + anchor_error * (-1) ** j, 0, 1)})
    m = pd.DataFrame(rows)
    c = m.drop(columns=["ybar", "dbar"])
    est = c.assign(method="ai_only_B0", est=m["dbar"], K_valid=100, K_used=100, decision_invalid=0, fallback=False)
    diag = m[["n", "rep"]].drop_duplicates().assign(K=100, valid_profiles=99, copies_excluded=0)
    return est, diag, c.assign(method="sample_mean", est=m["ybar"])


def test_accurate_anchor_wins_and_useless_anchor_does_not():
    good = A.analyse(*_data(.02))["comparisons"]
    assert good[good["comparison"].str.startswith("PRIMARY")]["better_by_rule"].all()
    bad = A.analyse(*_data(.45))["comparisons"]
    assert not bad[bad["comparison"].str.startswith("PRIMARY")]["better_by_rule"].any()


def test_anchor_half_equals_shrinkage_exactly():
    est, diag, base = _data(0)
    r = A.analyse(est.assign(est=.5), diag, base)
    p = r["comparisons"][r["comparisons"]["comparison"].str.startswith("PRIMARY")]
    assert np.allclose(p["delta"], 0) and r["tuned"]["combo_effective_weight"] == r["tuned"]["shrink_k"]


def test_schedule_mismatch_fallback_and_limits():
    est, diag, base = _data(.02)
    with pytest.raises(ValueError, match="same schedule"):
        A.analyse(est.iloc[1:], diag, base)
    with pytest.raises(ValueError, match="real sample"):
        A.analyse(est.assign(sample_hash=0), diag, base)
    e = est.copy(); e.loc[0, ["est", "fallback", "K_valid"]] = [np.nan, True, 0]
    r = A.analyse(e, diag.assign(valid_profiles=70), base)
    assert not r["validity"]["technically_valid"].any() and r["validity"]["fallback_rate"].iloc[0] > 0
    assert np.isfinite(r["comparisons"]["delta"]).all()


# v1.7 regression tests: three artificial failures and two latent bugs
def test_missing_rep_or_n_or_nan_cannot_pass():
    est, diag, base = _data(.02)
    sched = A.schedule((3, 20), 30, range(10))
    drop = lambda d: d[d["rep"] != 29]
    with pytest.raises(ValueError, match="same schedule"):          # same whole rep removed from both arms
        A.analyse(drop(est), drop(diag), drop(base), sched)
    with pytest.raises(ValueError, match="same schedule"):          # an interior rep: caught even without a schedule
        A.analyse(est[est["rep"] != 7], diag, base[base["rep"] != 7])
    with pytest.raises(ValueError, match="diagnostics"):            # a whole n missing from diagnostics
        A.analyse(est, diag[diag["n"] != 20], base, sched)
    e = est.copy(); e.loc[0, "est"] = np.nan                         # NaN mean, K_valid > 0, no fallback flag
    with pytest.raises(ValueError, match="non-finite"):
        A.analyse(e, diag, base, sched)
    with pytest.raises(ValueError, match="K = 50"):
        A.analyse(est, diag, base, sched, K=50)


def test_invalid_decision_denominator_by_branch_and_copy_rate():
    est, diag, base = _data(.02)
    e = est.assign(decision_invalid=1, branch="B1")
    v = A.validity(e, diag.assign(copies_excluded=9, valid_profiles=90))
    assert np.allclose(v["invalid_decision_rate"], 1 / 100) and np.allclose(v["copy_rate"], 9 / 90)
    v0 = A.validity(e.assign(branch="B0"), diag)
    assert np.allclose(v0.set_index("n")["invalid_decision_rate"], [1 / 103, 1 / 120])


def test_technical_failure_takes_priority_over_the_rule():
    est, diag, base = _data(.02)
    r = A.analyse(est, diag.assign(valid_profiles=np.where(diag["n"] == 3, 70, 99)), base)
    s = r["status"].set_index("n")["outcome"]
    assert s[3] == "technical failure" and s[20] == "better by rule"
