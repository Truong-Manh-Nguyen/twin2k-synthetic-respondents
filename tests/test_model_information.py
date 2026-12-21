"""What the model sees per sample (PROTOCOL §6 v1.3): exactly the n real profiles of S + allowed values."""
import json
import re

from scr.backends import MockBackend
from scr.pipeline import RunConfig, run_llm


class Recorder(MockBackend):
    def __init__(self):
        super().__init__(invalid_rate=0.0); self.seen = []

    def generate(self, messages_list, seeds, kind, **kw):
        self.seen += [(kind, m) for m in messages_list]
        return super().generate(messages_list, seeds, kind, **kw)


def test_profile_prompt_is_the_rep_sample_only(ctx, tmp_path):
    be = Recorder()
    rc = RunConfig(role="dev", ns=(3, 20), reps=2, items=tuple(ctx.lock["products"]["dev_products"][:1]), K=4,
                   base_seed=5, ckpt_dir=str(tmp_path / "ck"))
    run_llm(ctx, rc, be, "mock")
    prof = [m for k, m in be.seen if k == "profile"]
    assert len(prof) == 2 * 2 * 4
    allowed_keys = set(ctx.options)
    by_n = {}
    for m in prof:
        u = m[-1]["content"]
        lines = re.findall(r"^Respondent \d+: (\{.*\})$", u, flags=re.M)
        n = int(re.search(r"profiles of (\d+) real", u).group(1))
        assert len(lines) == n
        for l in lines:
            assert set(json.loads(l)) == allowed_keys                    # 14 demographics, nothing else
        low = u.lower()   # income labels contain "$" and citizenship "Yes", so test for price/answer wording
        assert "priced at" not in low and "purchase" not in low and "said they would" not in low and "qid9" not in low
        by_n.setdefault(n, set()).add(u)
    assert set(by_n) == {3, 20}
    assert all(len(v) == 2 for v in by_n.values())     # one distinct prompt per rep (K calls share it)
    assert len(allowed_keys) == 14
