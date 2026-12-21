"""CPU smoke test of the REAL TransformersBackend code path with a TINY RANDOM-WEIGHT Qwen3 model built offline.

Purpose: exercise chat-template rendering (enable_thinking), left padding, seeded sampling, first-token
P(YES) from raw logits, decoding, checkpoint/resume through `run_llm` on fixture data. Nothing is downloaded.
The model has random weights: its outputs are noise. This is a SOFTWARE test only, never evidence.

Usage: python tools/smoke_hf_backend_tiny.py OUT_DIR   (needs torch + transformers)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "fixtures")]

# A ChatML-style template with the Qwen3 `enable_thinking` switch (empty think block when off).
TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)


def build_tiny(path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    tk = Tokenizer(models.BPE(unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    corpus = ["YES NO Yes No yes no", '{"region": "South", "sex": "Female", "age_group": "30-49"}',
              "Would you buy this product priced at: $12.50? Answer YES or NO.", "Respondent 1: profile JSON"] * 50
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=special,
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.chat_template = TEMPLATE
    tok.save_pretrained(path)
    import torch
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                      eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
    Qwen3ForCausalLM(cfg).save_pretrained(path)


def main(out: str) -> dict:
    import yaml
    import make_fixtures
    from scr import data as D
    from scr.backends import TransformersBackend
    from scr.pipeline import RunConfig, run_llm
    from scr.prepare import build_context
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    mdir = out / "tiny_qwen3"
    if not (mdir / "config.json").exists():
        build_tiny(mdir)
    be = TransformersBackend(str(mdir), None, "float32", False, False, 48, 4, 1.0, 0.95, 4)
    if be.resolved_revision is None:      # local tiny model has no Hub commit: explicit test-only label
        be.resolved_revision = "local-tiny-random-test-only"
    res = {"dtype_used": be.dtype_used, "yes_ids": be.yes_ids, "no_ids": be.no_ids}
    rendered = be._render([{"role": "user", "content": "hi"}])
    res["think_block_off"] = "<think>\n\n</think>" in rendered
    g1 = be.generate([[{"role": "user", "content": "Answer YES or NO."}]] * 3, [1, 2, 3], "decision")
    g2 = be.generate([[{"role": "user", "content": "Answer YES or NO."}]] * 3, [1, 2, 3], "decision")
    res["same_seeds_same_text"] = [a.text for a in g1] == [b.text for b in g2]
    res["p_yes_in_0_1"] = all(r.p_yes is not None and 0.0 <= r.p_yes <= 1.0 for r in g1)
    # end-to-end on fixture data through run_llm (checkpointed), then resume
    make_fixtures.main(str(out / "data"), n=600, seed=7)
    b = D.load_bundle(D.manifest_from_local(out / "data"))
    cfg = yaml.safe_load(open(ROOT / "configs" / "experiment_v1.yaml"))
    cfg["lock_summary_path"] = None; cfg["min_valid_per_role"] = 20
    ctx, st = build_context(b, cfg, out / "data")
    assert ctx.gate_open and ctx.profiles_verified
    rc = RunConfig(role="dev", ns=(5,), reps=1, items=tuple(ctx.lock["products"]["dev_products"][:2]), K=4,
                   base_seed=cfg["design"]["base_seed"], ckpt_dir=str(out / "ckpt"), batch_items=4)
    t0 = time.time()
    est, diag, timing = run_llm(ctx, rc, be, "tiny-random-qwen3")
    res["run_llm_seconds"] = round(time.time() - t0, 2)
    res["timing"] = {k: v for k, v in timing.items() if isinstance(v, (int, float))}
    calls = {"n": 0}; orig = be.generate
    def counting(*a, **k):
        calls["n"] += 1; return orig(*a, **k)
    be.generate = counting
    est2, _, _ = run_llm(ctx, rc, be, "tiny-random-qwen3")
    res["resume_new_generate_calls"] = calls["n"]
    res["resume_identical"] = bool(est.reset_index(drop=True).equals(est2.reset_index(drop=True)))
    res["estimate_rows"] = len(est)
    res["note"] = "tiny random-weight model: software test only, outputs are noise"
    json.dump(res, open(out / "smoke_hf_tiny.json", "w"), indent=1, default=str)
    return res


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else "./smoke_hf_tiny"), indent=1, default=str))
