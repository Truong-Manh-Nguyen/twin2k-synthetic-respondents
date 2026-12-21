import numpy as np
import pandas as pd
import pytest

from scr import estimators as E
from scr.evaluate import paired_diff, summarize, variance_components


def test_formulas():
    y = np.array([1, 0, 0, 1, 1.0])
    assert E.sample_mean(y) == pytest.approx(0.6)
    assert E.beta_shrinkage(y, 0.5, 2) == pytest.approx(4 / 7)
    assert E.fixed_weight_combo(y, np.array([0, 0, 1, 1.0]), 0.5) == (pytest.approx((3 + 0.5 * 2) / (5 + 2)), False)
    r = E.synth_corrected(y, np.array([1, 1, 0, 0, 1.0]), np.array([0.0, 1.0]))
    assert r["unclipped"] == pytest.approx(0.5) and not r["clipped_flag"]


def test_zero_valid_fallbacks_and_clipping():
    y = np.array([1, 0, 1.0])
    assert np.isnan(E.ai_only(np.array([np.nan, np.nan])))
    assert E.fixed_weight_combo(y, np.array([np.nan]), 1.0) == (pytest.approx(2 / 3), True)
    r = E.synth_corrected(np.array([1, 1, 1.0]), np.array([0, 0, 0.0]), np.array([1.0, 1.0]))
    assert r["unclipped"] == pytest.approx(2.0) and r["clipped"] == 1.0 and r["clipped_flag"]
    assert np.isnan(E.synth_corrected(y, np.array([np.nan] * 3), np.array([1.0]))["unclipped"])


def test_tune_per_n_dev_only_ties_to_smaller():
    rows = []
    for n in (5, 20):
        for lam, err in ((0.0, .3), (0.25, .1), (0.5, .1), (1.0, .2)):
            for item in (1, 2):
                for rep in range(3):
                    rows.append({"method": "combo", "n": n, "rep": rep, "item": item, "lam": lam,
                                 "est": 0.5 + (err if n == 5 else (0.0 if lam == 1.0 else err)), "truth": 0.5})
    t = E.tune_per_n(pd.DataFrame(rows), "lam")
    assert t == {5: 0.25, 20: 1.0}


def test_bootstrap_expectation_equals_sample_mean():
    y = np.array([1, 0, 0, 0, 1.0])
    rng = np.random.default_rng(0)
    m = np.mean([E.bootstrap_augment(y, 100, rng) for _ in range(4000)])
    assert m == pytest.approx(y.mean(), abs=0.005)


def _res():
    rows = []
    # product 1: 2 reps, product 2: 4 reps -> equal product weight must hold
    for item, reps in ((1, 2), (2, 4)):
        for r in range(reps):
            rows += [{"method": "sample_mean", "n": 5, "rep": r, "item": item, "est": 0.5, "truth": 0.3},
                     {"method": "m", "n": 5, "rep": r, "item": item, "est": 0.4 if item == 1 else 0.6, "truth": 0.3}]
    return pd.DataFrame(rows)


def test_paired_sign_and_equal_product_weight():
    d, _ = paired_diff(_res())
    m1 = d[(d.method == "m") & (d.item == 1)]["d_se"].iloc[0]
    assert m1 == pytest.approx(0.04 - 0.01)          # positive = improvement
    overall, per, rep = summarize(_res(), n_boot=200)
    row = overall[overall.method == "m"].iloc[0]
    assert row["d_se"] == pytest.approx(((0.04 - 0.01) + (0.04 - 0.09)) / 2)


def test_duplicate_rows_raise():
    r = pd.concat([_res(), _res().iloc[:1]])
    with pytest.raises(ValueError):
        paired_diff(r)


def test_missing_baseline_truth_mismatch_sample_mismatch_raise():
    from scr.evaluate import ScheduleError
    r = _res()
    with pytest.raises(ScheduleError):
        paired_diff(r.drop(index=r[(r.method == "sample_mean") & (r.item == 2) & (r.rep == 3)].index))
    r2 = r.copy(); r2.loc[(r2.method == "m") & (r2.item == 1), "truth"] = 0.31
    with pytest.raises(ScheduleError):
        paired_diff(r2)
    r3 = r.assign(sample_hash="h"); r3.loc[r3.index[1], "sample_hash"] = "other"
    with pytest.raises(ScheduleError):
        paired_diff(r3)


def test_nonfinite_method_estimates_reported_not_skipped_silently():
    r = _res(); r.loc[(r.method == "m") & (r.item == 2) & (r.rep == 0), "est"] = np.nan
    overall, _, rep = summarize(r, n_boot=50)
    assert rep["failures_by_method"] == {"m": 1}
    assert overall.set_index("method").loc["m", "failures"] == 1


def test_schedule_validation():
    from scr.evaluate import ScheduleError
    r = _res()
    paired_diff(r, schedule=r[["method", "n", "rep", "item"]])
    with pytest.raises(ScheduleError):
        paired_diff(r.iloc[:-1], schedule=r[["method", "n", "rep", "item"]])
    with pytest.raises(ScheduleError):
        paired_diff(r, schedule=r[["method", "n", "rep", "item"]].iloc[:-1])


def test_repblock_bootstrap_resamples_reps():
    overall, _, _ = summarize(_res(), n_boot=200)
    row = overall.set_index("method").loc["m"]
    assert row["repblock_lo"] <= row["d_se"] <= row["repblock_hi"] and row["reps"] == 4


def test_variance_components():
    g = pd.DataFrame([{"n": 5, "item": 1, "rep": r, "gen": k, "est": 0.1 * r + 0.01 * k}
                      for r in range(3) for k in range(2)])
    v = variance_components(g)
    assert v.iloc[0]["var_generation"] == pytest.approx(0.00005)
