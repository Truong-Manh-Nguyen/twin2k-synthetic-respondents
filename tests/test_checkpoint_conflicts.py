"""Q10 addendum: append_many validates against existing keys and within the batch BEFORE writing."""
import pytest

from scr.backends import MockBackend
from scr.checkpoint import CheckpointError, JsonlStore
from scr.pipeline import RunConfig, run_llm


def test_conflict_within_batch_writes_nothing(tmp_path):
    s = JsonlStore(tmp_path / "a.jsonl", {"run": 1})
    with pytest.raises(CheckpointError):
        s.append_many([{"key": "k1", "value": 0}, {"key": "k1", "value": 1}])
    assert s.records == {} and s.size_bytes() == 0


def test_conflict_with_existing_key_raises_and_batch_not_written(tmp_path):
    s = JsonlStore(tmp_path / "a.jsonl", {"run": 1})
    assert s.append_many([{"key": "k1", "value": 0}]) == 1
    size = s.size_bytes()
    with pytest.raises(CheckpointError):
        s.append_many([{"key": "k2", "value": 5}, {"key": "k1", "value": 1}])
    assert s.size_bytes() == size and "k2" not in s.records and s.records["k1"]["value"] == 0
    s2 = JsonlStore(tmp_path / "a.jsonl", {"run": 1})      # reload: file unchanged
    assert set(s2.records) == {"k1"}


def test_identical_repeats_ignored(tmp_path):
    s = JsonlStore(tmp_path / "a.jsonl", {"run": 1})
    assert s.append_many([{"key": "k1", "value": 0}, {"key": "k1", "value": 0}]) == 1
    assert s.append_many([{"key": "k1", "value": 0}]) == 0
    assert s.n_duplicates == 2 and len(s.path.read_text().splitlines()) == 1


def test_record_without_key_rejected(tmp_path):
    s = JsonlStore(tmp_path / "a.jsonl", {"run": 1})
    with pytest.raises(CheckpointError):
        s.append_many([{"value": 0}])


class RevBackend(MockBackend):
    def __init__(self, rev):
        super().__init__(); self.rev = rev
    def model_identity(self):
        return {"model_id": "m", "requested_revision": self.rev, "resolved_revision": self.rev, "dtype_verified": "bfloat16"}


def test_model_revision_in_fingerprint_prevents_mixing(ctx, tmp_path):
    rc = RunConfig(role="dev", ns=(5,), reps=1, items=tuple(ctx.lock["products"]["dev_products"][:1]), K=3,
                   base_seed=1, ckpt_dir=str(tmp_path / "ck"))
    run_llm(ctx, rc, RevBackend("a" * 40), "same-slug")
    with pytest.raises(CheckpointError):
        run_llm(ctx, rc, RevBackend("b" * 40), "same-slug")


def test_real_backend_without_resolved_revision_refused(ctx, tmp_path):
    class NoRev(RevBackend):
        is_mock = False
        def model_identity(self):
            return {"model_id": "m", "requested_revision": None, "resolved_revision": None, "dtype_verified": None}
    rc = RunConfig(role="dev", ns=(5,), reps=1, items=tuple(ctx.lock["products"]["dev_products"][:1]), K=2,
                   base_seed=1, ckpt_dir=str(tmp_path / "ck"))
    with pytest.raises(RuntimeError):
        run_llm(ctx, rc, NoRev(None), "x")
