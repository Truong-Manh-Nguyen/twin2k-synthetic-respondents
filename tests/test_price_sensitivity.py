"""Pre-specified price sensitivity (PROTOCOL §2): reweighting only, outcome-free, never primary or tuned."""
from dataclasses import replace

import numpy as np
import pandas as pd

from scr import estimators as E
from scr.backends import MockBackend
from scr.pipeline import RunConfig, run_llm


def test_reweighting_identity_and_shift():
    li = np.array([0, 1, 2, 0, 1, 2]); d = np.array([1, 0, 0, 1, 0, np.nan])
    u = np.full(3, 1 / 3)
    assert np.isclose(E.reweighted_mean(d, E.price_weights(li, u, u)), np.nanmean(d))
    w = E.price_weights(li, u, np.array([1.0, 0.0, 0.0]))       # all mass on level 0
    assert np.isclose(E.reweighted_mean(d, w), 1.0)
    assert E.missing_alt_mass(li, d, np.array([0.2, 0.3, 0.5])) == 0.0
    assert np.isclose(E.missing_alt_mass(np.array([0, 1]), np.array([1, np.nan]), np.array([0.2, 0.3, 0.5])), 0.8)


def _run(ctx, tmp_path, **kw):
    rc = RunConfig(role="dev", ns=(5,), reps=2, items=tuple(ctx.lock["products"]["dev_products"][:2]), K=10,
                   base_seed=1, ckpt_dir=str(tmp_path / "ck"), combo_lambdas=(0.0, 0.5), **kw)
    return run_llm(ctx, rc, MockBackend(), "mock")[0]


def test_sensitivity_rows_labelled_and_no_extra_calls(ctx, tmp_path):
    assert ctx.alt_price_probs, "both candidate sources expected on the fixture"
    be = MockBackend()
    rc = RunConfig(role="dev", ns=(5,), reps=2, items=tuple(ctx.lock["products"]["dev_products"][:2]), K=10,
                   base_seed=1, ckpt_dir=str(tmp_path / "ck"), combo_lambdas=(0.0, 0.5))
    est, _, _ = run_llm(ctx, rc, be, "mock")
    calls_with = be.calls
    be2 = MockBackend()
    rc2 = replace(rc, ckpt_dir=str(tmp_path / "ck2"))
    est0, _, _ = run_llm(replace(ctx, alt_price_probs={}), rc2, be2, "mock")
    assert be2.calls == calls_with                               # reweighting adds no model calls
    sens = est[est["method"].str.contains("@pw:")]
    assert len(sens) and (sens["analysis"].str.startswith("sensitivity_price:")).all()
    prim = est[~est["method"].str.contains("@pw:")].drop(columns=["analysis", "alt_missing_mass"], errors="ignore")
    cols = [c for c in est0.columns]
    pd.testing.assert_frame_equal(prim[cols].reset_index(drop=True), est0.reset_index(drop=True))  # primary unchanged


def test_sensitivity_never_enters_tuning(ctx, tmp_path):
    est = _run(ctx, tmp_path)
    combo = est[est["method"].str.startswith("combo_B0")].copy()
    combo["est"] = np.where(combo["method"].str.contains("@pw:"), combo["truth"], combo["est"])  # perfect sens rows
    a = E.tune_per_n(combo, "param")
    b = E.tune_per_n(combo[~combo["method"].str.contains("@pw:")], "param")
    assert a == b


def test_alt_probs_are_outcome_free(bundle, cfg, tmp_path):
    from scr.prepare import build_context
    c1, _ = build_context(bundle, cfg, tmp_path / "a")
    w4 = bundle.w4.copy()
    q = [c for c in w4.columns if c.startswith("QID9_")]
    w4[q] = w4[q].sample(frac=1.0, random_state=0).to_numpy()   # scramble every purchase answer
    c2, _ = build_context(replace(bundle, w4=w4), dict(cfg, linkage={"min_cells": 10**9}), tmp_path / "b")
    assert c1.alt_price_probs == c2.alt_price_probs
