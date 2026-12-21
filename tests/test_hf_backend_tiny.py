"""Real TransformersBackend on a tiny random-weight Qwen3 built offline (skipped without torch/transformers)."""
import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None,
                                reason="torch/transformers not installed")


def test_tiny_qwen3_backend(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import smoke_hf_backend_tiny as s
    r = s.main(str(tmp_path))
    assert r["think_block_off"] and r["same_seeds_same_text"] and r["p_yes_in_0_1"]
    assert r["resume_new_generate_calls"] == 0 and r["resume_identical"]
