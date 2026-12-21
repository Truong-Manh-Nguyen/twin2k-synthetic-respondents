import json

import numpy as np
import pandas as pd
import pytest

from scr import prompts as P
from scr.backends import MockBackend
from scr.checkpoint import CheckpointError, JsonlStore
from scr.pipeline import RunConfig, run_baselines, run_llm


def _rc(ctx, ck):
    return RunConfig(role="dev", ns=(3, 5), reps=2, items=tuple(ctx.lock["products"]["dev_products"][:2]),
                     K=4, ckpt_dir=str(ck), batch_items=3)


def test_resume_identical_and_no_double_count(ctx, tmp_path):
    a, _, ta = run_llm(ctx, _rc(ctx, tmp_path / "a"), MockBackend(), "mock")
    with pytest.raises(RuntimeError):
        run_llm(ctx, _rc(ctx, tmp_path / "b"), MockBackend(fail_after=23), "mock")
    with pytest.raises(RuntimeError):
        run_llm(ctx, _rc(ctx, tmp_path / "b"), MockBackend(fail_after=17), "mock")
    b, _, tb = run_llm(ctx, _rc(ctx, tmp_path / "b"), MockBackend(), "mock")
    pd.testing.assert_frame_equal(a, b)
    assert ta["n_decision_records"] == tb["n_decision_records"]
    assert tb["store_duplicates_on_load"] == 0
    c, _, tc = run_llm(ctx, _rc(ctx, tmp_path / "b"), MockBackend(fail_after=0), "mock")   # all cached: no calls
    pd.testing.assert_frame_equal(a, c)


def test_same_real_sample_for_all_methods(ctx, tmp_path):
    rc = _rc(ctx, tmp_path / "c")
    base = run_baselines(ctx, rc)
    assert base.groupby(["n", "rep"])["sample_hash"].nunique().max() == 1


def test_jsonl_torn_tail_repaired(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps({"key": "a", "v": 1}) + "\n" + json.dumps({"key": "a", "v": 1}) + "\n" + '{"key": "b", "v"')
    s = JsonlStore(p)
    assert s.records["a"]["v"] == 1 and s.n_duplicates == 1 and s.repairs
    assert p.read_bytes().endswith(b"\n")
    assert s.append_many([{"key": "a", "v": 1}, {"key": "c"}, {"key": "c"}]) == 1     # dedupe within batch
    assert len(JsonlStore(p).records) == 2


def test_jsonl_corrupt_middle_and_conflicting_duplicate_raise(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps({"key": "a"}) + "\nnot json\n" + json.dumps({"key": "b"}) + "\n")
    with pytest.raises(CheckpointError):
        JsonlStore(p)
    p.write_text(json.dumps({"key": "a", "v": 1}) + "\n" + json.dumps({"key": "a", "v": 2}) + "\n")
    with pytest.raises(CheckpointError):
        JsonlStore(p)


def test_jsonl_fingerprint_mismatch_rejected(tmp_path):
    p = tmp_path / "f.jsonl"
    fp = {"model": "m1", "data": "d1", "prompt": "pv1", "config": "c1"}
    JsonlStore(p, fp).append_many([{"key": "a"}])
    JsonlStore(p, fp)
    for k in fp:
        with pytest.raises(CheckpointError):
            JsonlStore(p, {**fp, k: "changed"})


def test_changed_context_fingerprint_rejected_on_resume(ctx, tmp_path):
    rc = _rc(ctx, tmp_path / "fp")
    run_llm(ctx, rc, MockBackend(), "mock")
    class OtherDecoding(MockBackend):
        def decoding_params(self):
            return {**super().decoding_params(), "temperature": 0.3}
    with pytest.raises(CheckpointError):           # same model dir, changed decoding config
        run_llm(ctx, rc, OtherDecoding(), "mock")
    from scr import prompts as P
    assert (tmp_path / "fp" / "mock" / P.PROMPT_VERSION).exists()     # model/prompt version scope the dir
    from dataclasses import replace
    with pytest.raises(CheckpointError):
        run_llm(replace(ctx, fingerprint={**ctx.fingerprint, "data": "changed"}), rc, MockBackend(), "mock")


def test_gate_closed_blocks_runs(ctx, tmp_path):
    from dataclasses import replace
    from scr.pipeline import GateClosedError
    c = replace(ctx, gate_open=False)
    with pytest.raises(GateClosedError):
        run_baselines(c, _rc(ctx, tmp_path / "g"))
    with pytest.raises(GateClosedError):
        run_llm(c, _rc(ctx, tmp_path / "g"), MockBackend(), "mock")


def test_decision_and_profile_parsing():
    assert P.parse_decision("YES") == 1.0 and P.parse_decision("no.") == 0.0
    assert P.parse_decision("Maybe") is None
    opts = {"sex": ["Male", "Female"], "age_group": ["18-29", "30-49"]}
    assert P.parse_profile('<think>x</think>{"sex": "Male", "age_group": "18-29"}', opts)[1] == "ok"
    assert P.parse_profile('{"sex": "Other", "age_group": "18-29"}', opts)[1] == "bad_value:sex"
    assert P.parse_profile('{"sex": "Male"}', opts)[1] == "wrong_keys"


def test_decision_prompt_has_no_outcomes_in_B0(ctx):
    m = P.decision_messages("- sex: Male", "Soup", "X soup", 199)
    assert "said they would purchase" not in m[-1]["content"]
    assert "$1.99" in m[-1]["content"]
    m1 = P.decision_messages("- sex: Male", "Soup", "X soup", 0, b1=(5, 2))
    assert "2 said they would purchase" in m1[-1]["content"] and "free" in m1[-1]["content"]


def test_frame_truth_gap_dev_only(ctx):
    from scr.guard import LockedOutcomeError
    from scr.pipeline import frame_truth_gap
    g = frame_truth_gap(ctx, "dev", list(ctx.lock["products"]["dev_products"]))
    assert len(g) == 10 and g["frame_vs_truth_gap"].notna().all()
    with pytest.raises(LockedOutcomeError):
        frame_truth_gap(ctx, "test", list(ctx.lock["products"]["test_products"]))
