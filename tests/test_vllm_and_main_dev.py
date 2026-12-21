"""vLLM backend (with a fake `vllm` module: no GPU, no model) and the locked main dev run."""
import math
import sys
import types

import pytest
from test_pilot_gate import REV40, good, lock, status  # noqa: F401

from scr.guard import DEFERRED_DECISIONS, PILOT_DECISIONS, freeze_protocol, main_dev_run_problems, unlock_problems
from scr.utils import sha256_file


class _Tok:
    ids = {"YES": 1, " YES": 2, "Yes": 3, "NO": 4, " NO": 5, "No": 6}

    def encode(self, w, add_special_tokens=False):
        return [self.ids[w], 99]

    def apply_chat_template(self, m, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        return m[-1]["content"]


def _fake(monkeypatch, dtype="torch.bfloat16"):
    seen = {}

    class LLM:
        def __init__(self, **kw):
            seen["init"] = kw
            self.model_config = types.SimpleNamespace(dtype=dtype, revision=kw["revision"],
                                                      hf_config=types.SimpleNamespace(_commit_hash=kw["revision"]))

        def get_tokenizer(self):
            return _Tok()

        def generate(self, texts, sp, use_tqdm):
            seen["sp"] = sp
            lp = [{1: types.SimpleNamespace(logprob=math.log(.6)), 4: types.SimpleNamespace(logprob=math.log(.2))}]
            return [types.SimpleNamespace(prompt_token_ids=[0] * 7, outputs=[types.SimpleNamespace(
                text=f"YES {t}", token_ids=[1, 2], logprobs=lp if "logprobs" in s else None)]) for t, s in zip(texts, sp)]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=lambda **k: k, __version__="0"))
    return seen


def test_vllm_backend_settings_seeds_and_p_yes(monkeypatch):
    from scr.backends import VLLMBackend
    seen = _fake(monkeypatch)
    be = VLLMBackend("Qwen/Qwen3-8B", REV40)
    assert seen["init"]["dtype"] == "bfloat16" and seen["init"]["revision"] == seen["init"]["tokenizer_revision"] == REV40
    r = be.generate([[{"content": "a"}], [{"content": "b"}]], [11, 22], "decision")
    assert [x.text for x in r] == ["YES a", "YES b"] and r[0].p_yes == pytest.approx(.75)
    assert [s["seed"] for s in seen["sp"]] == [11, 22]
    assert all(s["top_k"] == 0 and s["top_p"] == .95 and s["temperature"] == 1.0 and s["max_tokens"] == 4 for s in seen["sp"])
    p = be.generate([[{"content": "a"}]], [1], "profile")[0]
    assert p.p_yes is None and p.n_in == 7 and p.n_out == 2 and seen["sp"][0]["max_tokens"] == 256
    assert be.decoding_params()["engine"]["name"] == "vllm" and be.model_identity()["resolved_revision"] == REV40


def test_vllm_backend_refuses_wrong_precision_or_unpinned_model(monkeypatch):
    from scr.backends import VLLMBackend
    _fake(monkeypatch, dtype="torch.float16")
    with pytest.raises(RuntimeError, match="float16"):
        VLLMBackend("Qwen/Qwen3-8B", REV40)
    with pytest.raises(ValueError, match="40-hex"):
        VLLMBackend("Qwen/Qwen3-8B", "main")


def test_main_dev_run_is_locked_until_qc2_and_freeze(lock, tmp_path):  # noqa: F811
    prot = tmp_path / "PROTOCOL.md"
    prot.write_text("v", encoding="utf-8")
    fr = freeze_protocol(lock, prot, tmp_path / "f.json", "author", "2026-12-20",
                         decisions={d: "confirmed" for d in PILOT_DECISIONS + DEFERRED_DECISIONS})
    rec = {**good(lock), "qc2_reviewer": "independent", "qc2_verdict": "PASS", "engine": "vllm"}
    assert main_dev_run_problems(rec, lock, status(), fr, prot) == []
    assert main_dev_run_problems(None, lock, status(), fr, prot)
    assert main_dev_run_problems(good(lock), lock, status(), fr, prot)                 # a pilot approval is not enough
    assert main_dev_run_problems(rec, lock, status(), None, prot)
    assert main_dev_run_problems({**rec, "qc2_verdict": "REVISE"}, lock, status(), fr, prot)
    assert main_dev_run_problems(rec, lock, status(test_unlocked=True), fr, prot)
    late = {**good(lock), "engine": "vllm", "qc2_verdict": "DEFERRED_BY_AUTHOR", "author_instruction": "run, review later",
            "protocol_sha256": sha256_file(prot)}                                     # review after the run
    assert main_dev_run_problems(late, lock, status(), None, prot) == []
    assert main_dev_run_problems({**late, "author_instruction": ""}, lock, status(), None, prot)
    assert main_dev_run_problems({**late, "protocol_sha256": "0" * 64}, lock, status(), None, prot)
    assert unlock_problems(lock, late, None)                                          # never opens the test
    prot.write_text("changed", encoding="utf-8")
    assert main_dev_run_problems(late, lock, status(), None, prot)
    assert any("PROTOCOL" in x for x in main_dev_run_problems(rec, lock, status(), fr, prot))


def test_dev_prior_covers_test_products_without_reading_test_outcomes(ctx):
    """shrink_devprior on a test product uses the mean rate of all dev products (dev_frame only)."""
    dev, test = ctx.lock["products"]["dev_products"], ctx.lock["products"]["test_products"]
    assert set(ctx.dev_prior) == set(dev) | set(test) and not ctx.guard.unlocked
    rate = ctx.guard.outcomes(ctx.y_long, {"dev_frame"}, set(dev)).dropna(subset=["y"]).groupby("item")["y"].mean()
    assert all(ctx.dev_prior[j] == pytest.approx(rate.mean()) for j in test)
    assert all(ctx.dev_prior[j] == pytest.approx(rate.drop(j).mean()) for j in dev)


def test_main_dev_command_runs_resumes_and_stays_on_dev(tmp_path, monkeypatch):
    """Software test with the mock backend on fixture data; only the approval/runtime checks are replaced."""
    import json

    import make_fixtures
    import pandas as pd
    import yaml

    import scr.backends as B
    import scr.guard as G
    from conftest import ROOT
    from scr import cli
    made = []

    def fake(*a, **k):
        made.append(B.MockBackend())
        return made[-1]

    make_fixtures.main(str(tmp_path / "d"), n=600, seed=7)
    c = yaml.safe_load((ROOT / "configs" / "experiment_v1.yaml").read_text(encoding="utf-8"))
    c.update(lock_summary_path=None, min_valid_per_role=20)
    c["design"].update(ns=[5, 20], reps=2, K=4)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c), encoding="utf-8")
    (tmp_path / "d" / "MAIN_DEV_APPROVAL.json").write_text(json.dumps(
        {"engine": "vllm", "model_id": "Qwen/Qwen3-8B", "model_revision": REV40, "dtype": "bfloat16"}), encoding="utf-8")
    argv = ["main-dev", "--config", str(tmp_path / "c.yaml"), "--data-dir", str(tmp_path / "d"),
            "--out", str(tmp_path / "o"), "--ckpt-dir", str(tmp_path / "k")]
    monkeypatch.setattr(B, "VLLMBackend", fake)
    with pytest.raises(SystemExit, match="blocked"):
        cli.main(argv)
    assert not made                                                     # blocked before any model is constructed
    monkeypatch.setattr(G, "main_dev_run_problems", lambda *a: [])
    monkeypatch.setattr(G, "pilot_runtime_problems", lambda *a: [])
    cli.main(argv)
    est = pd.read_csv(tmp_path / "o" / "dev_main_llm_estimates.csv")
    cli.main(argv)
    assert made[0].calls > 0 and made[1].calls == 0                     # resume: no new model calls
    pd.testing.assert_frame_equal(est, pd.read_csv(tmp_path / "o" / "dev_main_llm_estimates.csv"))
    g2 = pd.read_csv(tmp_path / "o" / "dev_gens2_llm_estimates.csv")
    assert set(est["n"]) == {5, 20} and set(est["gen"]) == {0} and set(g2["gen"]) == {0, 1} and g2["rep"].nunique() == 10
    assert est["item"].nunique() == 10 and (tmp_path / "o" / "dev_main_baselines.csv").exists()
