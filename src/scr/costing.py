"""Compute budget from a MEASURED pilot timing file (P3/P4). Planning only.

Nothing here is a measurement: it scales measured seconds-per-call from the pilot to the design's call counts.
A timing file from the MockBackend gives a software check only (`is_mock` is carried into the output).
"""
from __future__ import annotations

import pandas as pd


def design_calls(ns, reps: int, K: int, n_items: int, gens: int = 1, branches=("B0",)) -> dict:
    """Call counts for ONE model and ONE role (dev or test), before retries."""
    cells = len(ns) * reps * gens
    prof = cells * K
    synth_dec = prof * n_items * len(branches)
    real_dec = sum(ns) * reps * gens * n_items * (1 if "B0" in branches else 0)   # f_real only in B0
    return {"profile": prof, "decision": synth_dec + real_dec, "decision_synth": synth_dec, "decision_real": real_dec}


def per_call_rates(timing: dict) -> dict:
    """Seconds per call and retry overhead by kind, from one pilot run that generated new records."""
    out = {}
    for kind in ("profile", "decision"):
        calls, new = timing.get(f"{kind}_calls", 0), timing.get(f"{kind}_new_records", 0)
        if not calls or not new:
            raise ValueError(f"timing has no newly generated {kind} records (was it a fully cached re-run?)")
        out[kind] = {"sec_per_call": timing[f"{kind}_seconds"] / calls, "calls_per_record": calls / new,
                     "tokens_out_per_call": timing.get(f"{kind}_tokens_out", 0) / calls}
    return out


def budget_table(timing: dict, design: dict, n_dev_items: int = 10, n_test_items: int = 10,
                 models=(1, 2), gens2_subdesign: dict | None = None, branch_sets=(("B0",), ("B0", "B1")),
                 safety: float = 1.3, load_hours_per_model: float = 0.0, cu_per_hour: float | None = None) -> pd.DataFrame:
    """GPU-hours for the main design (dev tuning run + test run), per number of models and branch set.
    `safety` covers restarts and variable output length; stated in the table.
    `cu_per_hour`: the Colab compute-unit rate of the GPU used, read by the user from Colab's Resources panel
    (not hard-coded: Colab changes it). If given, compute units are added; otherwise the column is None."""
    r = per_call_rates(timing)
    rows = []
    for br in branch_sets:
        calls = {"profile": 0.0, "decision": 0.0}
        for n_items in (n_dev_items, n_test_items):
            c = design_calls(design["ns"], design["reps"], design["K"], n_items, 1, br)
            for k in calls:
                calls[k] += c[k]
            if gens2_subdesign:
                g = design_calls(gens2_subdesign["ns"], gens2_subdesign["reps"], design["K"], n_items, 1, br)
                for k in calls:
                    calls[k] += g[k]          # one extra generation on the sub-design
        sec = sum(calls[k] * r[k]["calls_per_record"] * r[k]["sec_per_call"] for k in calls)
        for m in models:
            rows.append({"models": m, "branches": "+".join(br), "profile_calls": int(calls["profile"]) * m,
                         "decision_calls": int(calls["decision"]) * m,
                         "gpu_hours_point": m * (sec / 3600 + load_hours_per_model),
                         "gpu_hours_with_safety": m * (sec / 3600 * safety + load_hours_per_model),
                         "safety_factor": safety, "source_is_mock": bool(timing.get("is_mock", False))})
            rows[-1]["compute_units_with_safety"] = (rows[-1]["gpu_hours_with_safety"] * cu_per_hour
                                                     if cu_per_hour else None)
    return pd.DataFrame(rows)
