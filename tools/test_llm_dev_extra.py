"""Software tests of the secondary numbers on made-up estimates (no model, no real data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_dev_extra as X  # noqa: E402
from test_analyze_llm_dev import _data  # noqa: E402


def _full(err):
    est, diag, base = _data(err)
    b = base.set_index(["n", "rep", "item"])["est"]
    y = est.set_index(["n", "rep", "item"]).index.map(b).to_numpy()
    c = dict(model="m", branch="B0", gen=0)
    rows = [est.assign(**c), est.assign(method="synthcorr_B0", est=y, est_unclipped=y, **c)]
    rows += [est.assign(method=f"combo_B0_l{k:g}", est=(est.n * y + k * 100 * est.est) / (est.n + k * 100), param=k, **c) for k in (0., .05, 1.)]
    rows += [r.assign(method=r["method"] + "@pw:s", analysis="sensitivity_price:s") for r in list(rows) if not r["method"].iloc[0].startswith("synth")]
    diag = diag.assign(K_used=99, unique_used=50, mean_attempts=1.1, entropy_real=1., entropy_synth=.5, synth_pairwise_overlap=.4)
    return pd.concat(rows, ignore_index=True), diag, base.assign(model="none", branch="none", gen=0), pd.concat([est.assign(gen=g) for g in (0, 1)])


def test_extra_numbers_agree_with_the_primary_analysis_and_anchors_use_other_products_only():
    r = X.extra(*_full(.1))
    p = {x["n"]: x for x in r["comparisons"] if x["comparison"].startswith("PRIMARY")}
    for n in (3, 20):
        assert np.isclose(r["mse"]["shrink_tuned"][n] - r["mse"]["combo_tuned"][n], p[n]["delta"], atol=1e-6)
        assert np.isclose(np.mean([x["d_primary"] for x in r["per_product"] if x["n"] == n]), p[n]["delta"], atol=1e-6)
        assert all(np.isclose(x["fbar"], x["dbar"], atol=1e-6) for x in r["per_product"])     # synthcorr = ybar means f = d
        assert all(abs(v["var_generation"]) < 1e-12 for v in r["variance_gens2"])
    m = X.A.build(*(lambda e, d, b, _: (e, b))(*_full(.1)))
    m2 = m.assign(truth=np.where(m["item"] == 0, .99, m["truth"]))                           # product 0's truth must not reach its own anchor
    for cal in (True, False):
        k = (m["item"] == 0).to_numpy()
        assert np.allclose(X.loo_anchor(m, cal)[k], X.loo_anchor(m2, cal)[k])


def test_fbar_is_read_directly_or_refused_and_price_check_uses_primary_weight():
    est, diag, base, est2 = _full(.1)
    m = X.A.build(est, base)
    s = est[est["method"] == "synthcorr_B0"].set_index(["n", "rep", "item"])
    import pytest
    with pytest.raises(ValueError, match="fbar"):
        X.real_profile_mean(m.assign(decision_invalid=np.r_[1, np.zeros(len(m) - 1)]), s)
    assert np.allclose(X.real_profile_mean(m.assign(fbar_real=.3), s), .3)
    r = X.extra(est, diag, base, est2)
    pw = r["price_primary_weight"]
    assert pw and all(np.isclose(x["delta_A1"], x["delta_reweighted"]) for x in pw)   # identical rows -> no change
    assert not any(x["price_assumption_sensitive"] for x in pw)
