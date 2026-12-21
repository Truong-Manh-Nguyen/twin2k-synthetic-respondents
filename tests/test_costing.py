import pytest

from scr.costing import budget_table, design_calls, per_call_rates


def test_design_calls_match_protocol_section9():
    c = design_calls([3, 5, 10, 20, 50], 30, 100, 10)
    assert c["profile"] == 15_000 and c["decision_synth"] == 150_000 and c["decision_real"] == 26_400
    assert design_calls([5], 1, 10, 2, branches=("B0", "B1"))["decision"] == 10 * 2 * 2 + 5 * 2


def test_budget_scales_and_refuses_cached_runs():
    t = {"profile_seconds": 100.0, "profile_calls": 50, "profile_new_records": 40,
         "decision_seconds": 10.0, "decision_calls": 200, "decision_new_records": 180, "is_mock": True}
    r = per_call_rates(t)
    assert r["profile"]["sec_per_call"] == 2.0 and r["profile"]["calls_per_record"] == 1.25
    tab = budget_table(t, {"ns": [3, 5, 10, 20, 50], "reps": 30, "K": 100}, safety=1.0)
    one = tab[(tab.models == 1) & (tab.branches == "B0")].iloc[0]
    want = (30_000 * 1.25 * 2.0 + 352_800 * (200 / 180) * 0.05) / 3600
    assert one["gpu_hours_point"] == pytest.approx(want)
    two = tab[(tab.models == 2) & (tab.branches == "B0")].iloc[0]
    assert two["gpu_hours_point"] == pytest.approx(2 * want) and one["source_is_mock"]
    with pytest.raises(ValueError):
        per_call_rates({"profile_calls": 0})
