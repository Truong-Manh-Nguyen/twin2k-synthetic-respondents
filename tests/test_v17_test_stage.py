"""PROTOCOL v1.7: test-stage gate, ML prior arms, fbar_real and the frozen-weight test analysis. SYNTHETIC data and
the mock backend only: software tests, never evidence."""
import json
import sys

import numpy as np
import pandas as pd
import pytest
from test_pilot_gate import REV40, good, lock, status  # noqa: F401

from scr.guard import DEFERRED_DECISIONS, PILOT_DECISIONS, freeze_protocol, main_test_run_problems
from scr.utils import sha256_file

DEC = {d: "confirmed" for d in PILOT_DECISIONS + DEFERRED_DECISIONS}


def test_main_test_gate_needs_qc2_pass_freeze_current_protocol_and_unlock(lock, tmp_path):  # noqa: F811
    prot = tmp_path / "PROTOCOL.md"
    prot.write_text("v1.7", encoding="utf-8")
    fr = freeze_protocol(lock, prot, tmp_path / "f.json", "author", "2026-12-20", decisions=DEC)
    rec = {**good(lock), "qc2_reviewer": "independent", "qc2_verdict": "PASS", "engine": "vllm",
           "protocol_sha256": fr["protocol_sha256"]}
    ok = status(test_unlocked=True)
    assert main_test_run_problems(rec, lock, ok, fr, prot) == []
    assert main_test_run_problems(rec, lock, status(), fr, prot)                          # still locked
    assert main_test_run_problems({**rec, "qc2_verdict": "DEFERRED_BY_AUTHOR"}, lock, ok, fr, prot)
    assert main_test_run_problems(rec, lock, ok, None, prot)
    assert main_test_run_problems({**rec, "protocol_sha256": "0" * 64}, lock, ok, fr, prot)
    assert main_test_run_problems({**rec, "engine": "x"}, lock, ok, fr, prot)
    prot.write_text("edited after freeze", encoding="utf-8")
    assert any("PROTOCOL" in p for p in main_test_run_problems(rec, lock, ok, fr, prot))


def test_ml_prior_is_out_of_person_and_out_of_product_on_dev(ctx):
    from scr import mlprior
    dev = [int(j) for j in ctx.lock["products"]["dev_products"]]
    frame = sorted(set(ctx.lock["pids_by_role"]["dev_frame"]) & ctx.codes_complete)[:60]
    seen = []
    orig = mlprior.predictions
    def spy(train, profiles, options, predict_pids, target_items, *a, **k):
        seen.append((set(train["item"]), set(train["pid"]), set(predict_pids), set(target_items)))
        return orig(train, profiles, options, predict_pids, target_items, *a, **k)
    mlprior.predictions = spy
    try:
        tab = mlprior.prior_table(ctx, "dev", dev[:3], frame, "logit", 1)
    finally:
        mlprior.predictions = orig
    assert seen and all(not (ti & tj) for ti, _, _, tj in seen)           # target product never in training
    assert all(not (tp & pp) for _, tp, pp, _ in seen)                    # predicted person never in training
    assert all(ti <= set(dev) for ti, _, _, _ in seen)
    assert len(tab) == 3 * len(frame) and all(0 < v < 1 for v in tab.values())
    eq = mlprior.dev_prior_equal(ctx, "dev", dev)
    rate = mlprior.training_rows(ctx, "dev").groupby("item")["y"].mean()
    assert all(np.isclose(eq[j], rate.drop(j).mean()) for j in dev)
    with pytest.raises(Exception):                         # guard is locked: no test outcome
        ctx.guard.outcomes(ctx.y_long, {"test_frame"}, set(ctx.lock["products"]["test_products"]))


def test_ppi_and_calibrated_arms_fall_back_only_in_flagged_cells():
    import sys
    from conftest import ROOT
    sys.path.insert(0, str(ROOT / "tools"))
    import analyze_llm as AL
    m = pd.DataFrame({"n": [3, 3, 3], "ybar": [.2, .4, .6], "dbar": [.8, np.nan, .7], "fallback": [False, True, False],
                      "K_valid": [100, 0, 100], "n_real_valid": [3, 3, 0], "truth": [.3, .3, .3]})
    f = np.array([.5, .5, np.nan])
    assert np.allclose(AL.ppi(m, 1.0, f), [.5, .4, .6])                  # only the two flagged cells use ybar
    with pytest.raises(ValueError):
        AL.ppi(m.assign(fallback=False), 1.0, f)                          # NaN dbar without the K_valid = 0 flag
    with pytest.raises(ValueError):
        AL.ppi(m.assign(n_real_valid=3), 1.0, f)                          # NaN fbar with real answers present
    with pytest.raises(ValueError, match="no PPI lambda"):
        AL.pick_ppi(m, {5: 1.0}, f)


def test_full_test_stage_on_fixture(tmp_path, monkeypatch):
    """main-dev -> baselines-v17 -> freeze + unlock records -> main-test -> frozen-weight analysis (mock backend)."""
    import make_fixtures
    import yaml

    import scr.backends as B
    import scr.guard as G
    from conftest import ROOT
    from scr import cli
    load_lock = lambda p: json.loads(p.read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT / "tools"))
    import analyze_llm as AL

    monkeypatch.setattr(B, "VLLMBackend", lambda *a, **k: B.MockBackend())
    monkeypatch.setattr(G, "main_dev_run_problems", lambda *a: [])
    monkeypatch.setattr(G, "pilot_runtime_problems", lambda *a: [])
    monkeypatch.setattr(cli, "TEST_DESIGN", {"ns": [5, 20], "reps": 3, "K": 4})
    d = tmp_path / "d"
    make_fixtures.main(str(d), n=600, seed=7)
    c = yaml.safe_load((ROOT / "configs" / "experiment_v1.yaml").read_text(encoding="utf-8"))
    c.update(lock_summary_path=None, min_valid_per_role=20)
    c["design"].update(ns=[5, 20], reps=3, K=4)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c), encoding="utf-8")
    (d / "MAIN_DEV_APPROVAL.json").write_text(json.dumps({"engine": "vllm", "model_id": "Qwen/Qwen3-8B",
                                                           "model_revision": REV40, "dtype": "bfloat16"}), encoding="utf-8")
    base = ["--config", str(tmp_path / "c.yaml"), "--data-dir", str(d), "--ckpt-dir", str(tmp_path / "k")]
    cli.main(["main-dev", *base, "--out", str(tmp_path / "dev")])
    cli.main(["baselines-v17", *base, "--out", str(tmp_path / "dev")])
    v17 = pd.read_csv(tmp_path / "dev" / "dev_v17_baselines.csv")
    assert {"xgbprior_k5", "logitprior_k5", "devprior_k5", "sample_mean"} <= set(v17["method"])

    prot = tmp_path / "PROTOCOL.md"
    prot.write_text("frozen v1.7", encoding="utf-8")
    lk = load_lock(d / "split_lock.json")
    fr = freeze_protocol(lk, prot, d / "protocol_freeze.json", "author", "2026-12-20", decisions=DEC)
    rec = {"engine": "vllm", "model_id": "Qwen/Qwen3-8B", "model_revision": REV40, "dtype": "bfloat16",
           "qc2_verdict": "PASS", "qc2_reviewer": "x", "protocol_sha256": fr["protocol_sha256"]}
    (d / "MAIN_TEST_APPROVAL.json").write_text(json.dumps(rec), encoding="utf-8")
    targs = ["main-test", *base, "--out", str(tmp_path / "test"), "--protocol", str(prot)]
    with pytest.raises(SystemExit, match="blocked"):                    # no unlock record yet: refused
        cli.main(targs)
    (d / "UNLOCK_TEST.json").write_text(json.dumps({"approved_by": "author", "date": "2026-12-20", "qc1_verdict": "PASS",
                                                    "qc2_verdict": "PASS", "lock_hash": lk["lock_hash"],
                                                    "protocol_sha256": fr["protocol_sha256"]}), encoding="utf-8")
    real = G.main_test_run_problems
    seen = {}
    def gate(rec_, lock_, status_, freeze_, prot_):
        seen["unlocked"] = status_["test_unlocked"]
        return [p for p in real(rec_, lock_, status_, freeze_, prot_) if not p.startswith(("missing", "date", "qc1", "real_cpu",
                "pre-pilot", "branch", "gpu", "runtime", "lock_hash", "data", "linkage", "profile"))]
    monkeypatch.setattr(G, "main_test_run_problems", gate)
    cli.main(targs)
    assert seen["unlocked"] is True
    te = pd.read_csv(tmp_path / "test" / "test_main_llm_estimates.csv")
    assert set(te["item"]) == set(lk["products"]["test_products"]) and np.isfinite(te["fbar_real"]).all()
    assert (te["n_real_valid"] == te["n"]).all()
    tb = pd.read_csv(tmp_path / "test" / "test_main_baselines.csv")
    assert {"xgbprior_k5", "devprior_k5"} <= set(tb["method"])

    froz = AL.tune_on_dev(AL.read_dev(tmp_path / "dev"), c, AL.lock_items(lk)[0])
    with pytest.raises(ValueError, match="frozen"):
        AL.run(tmp_path / "dev", tmp_path / "test", c, lk, {"params": {**froz["params"], "ppi_lambda": {5: 9, 20: 9}}})
    r = AL.run(tmp_path / "dev", tmp_path / "test", c, lk, json.loads(json.dumps(froz, default=float)))
    p = r["tuned"]["params"]
    assert set(p["combo_w"]) == {5, 20} and set(p["xgb_k"]) == {5, 20} and set(p["ppi_lambda"]) == {5, 20}
    h = r["hypotheses"]
    assert h["comparison"].str[:3].tolist().count("H1 ") == 2 and np.isfinite(h["delta"]).all()
    assert set(r["status"]["hypothesis"].str[:3]) == {"H1 ", "H2a", "H2b", "H3:"}
