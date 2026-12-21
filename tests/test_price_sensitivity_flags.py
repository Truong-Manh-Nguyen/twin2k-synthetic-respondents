import numpy as np
import pandas as pd
import pytest

from scr.evaluate import price_sensitivity_flags


def frame(shift_pw=0.0, prim_gain=0.02, reps=20, items=(1, 2, 3), seed=0):
    rng = np.random.default_rng(seed); rows = []
    for rep in range(reps):
        for it in items:
            truth = 0.4; y = truth + rng.normal(0, .2)
            common = dict(model="m", branch="B0", gen=0, n=5, rep=rep, item=it, truth=truth, sample_hash=rep)
            rows.append({**common, "method": "sample_mean", "est": y})
            prim = truth + (y - truth) * 0.7                   # better than sample mean
            for lam in (0.0, 0.25):
                rows.append({**common, "method": f"combo_B0_l{lam:g}", "est": prim if lam == 0.25 else y})
                rows.append({**common, "method": f"combo_B0_l{lam:g}@pw:src", "est": (prim if lam == 0.25 else y) + shift_pw})
            rows.append({**common, "method": "ai_only_B0", "est": prim})
            rows.append({**common, "method": "ai_only_B0@pw:src", "est": prim + shift_pw})
    return pd.DataFrame(rows)


def test_refuses_pilot_and_missing_lambda():
    with pytest.raises(ValueError):
        price_sensitivity_flags(frame(), {5: 0.25}, "pilot")
    with pytest.raises(ValueError):
        price_sensitivity_flags(frame(), {}, "main_dev")


def test_no_shift_not_flagged_and_locked_lambda_used():
    out = price_sensitivity_flags(frame(0.0), {5: 0.25}, "main_dev", n_boot=200)
    assert not out["price_assumption_sensitive"].any()
    assert set(out.loc[out.family == "combo", "method"]) == {"combo_B0_l0.25"}
    assert np.allclose(out["difference"], 0)


def test_large_shift_flagged():
    out = price_sensitivity_flags(frame(0.3), {5: 0.25}, "main_test", n_boot=200)
    assert out["price_assumption_sensitive"].all()
