"""LLM backends.

MockBackend: deterministic, CPU-only, used ONLY for software tests and fixture dry runs. Its outputs
are not model outputs and must never be reported as results.
TransformersBackend: Hugging Face transformers on GPU (Colab). Imports torch lazily.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import numpy as np

from .utils import derive_seed


@dataclass
class GenResult:
    text: str
    p_yes: float | None = None          # P(YES)/(P(YES)+P(NO)) from first-token logits if available
    n_in: int = 0
    n_out: int = 0
    seconds: float = 0.0


class MockBackend:
    name = "mock-v1"
    is_mock = True

    def __init__(self, invalid_rate: float = 0.05, fail_after: int | None = None):
        self.invalid_rate = invalid_rate
        self.fail_after = fail_after    # simulate a crash after this many calls (resume tests)
        self.calls = 0

    def decoding_params(self) -> dict:
        return {"backend": self.name, "invalid_rate": self.invalid_rate}

    def model_identity(self) -> dict:
        return {"model_id": self.name, "requested_revision": None, "resolved_revision": "mock", "dtype_verified": None}

    def _tick(self):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("simulated interruption")

    def generate(self, messages_list: list[list[dict]], seeds: list[int], kind: str, **_) -> list[GenResult]:
        out = []
        for msgs, seed in zip(messages_list, seeds):
            self._tick()
            rng = np.random.default_rng(seed)
            user = msgs[-1]["content"]
            if rng.random() < self.invalid_rate:
                out.append(GenResult(text="I am not sure.", n_in=len(user) // 4, n_out=4))
                continue
            if kind == "profile":
                ex = [json.loads(m) for m in re.findall(r"Respondent \d+: (\{.*\})", user)]
                keys = list(ex[0].keys())
                prof = {k: ex[rng.integers(len(ex))][k] for k in keys}  # attribute-wise resample
                out.append(GenResult(text=json.dumps(prof), n_in=len(user) // 4, n_out=60))
            else:
                m = re.search(r"priced at: \$(\d+(?:\.\d+)?)", user)
                price = float(m.group(1)) if m else 0.0
                inc = 0.4 if "100,000 or more" in user else 0.0
                p = 1 / (1 + np.exp(-(0.8 + inc - 0.12 * price)))
                out.append(GenResult(text="YES" if rng.random() < p else "NO", p_yes=float(p),
                                     n_in=len(user) // 4, n_out=1))
        return out


class TransformersBackend:
    """Greedy-free sampling with per-item seeds; batch=1 per item keeps exact resume determinism.

    For throughput, set batch_size>1 (per-batch seed); determinism then holds per batch layout,
    which the checkpoint keys record.
    """
    is_mock = False

    def __init__(self, model_id: str, revision: str | None = None, dtype: str = "bfloat16",
                 load_in_4bit: bool = False, enable_thinking: bool = False, max_new_tokens_profile: int = 256,
                 max_new_tokens_decision: int = 4, temperature: float = 1.0, top_p: float = 0.95,
                 batch_size: int = 8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.model_id, self.revision = model_id, revision
        self.name = f"{model_id}@{revision or 'main'}"
        kw = {"revision": revision}
        self.tok = AutoTokenizer.from_pretrained(model_id, **kw)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        mkw = dict(kw, device_map="auto")
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            mkw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        else:
            if dtype == "bfloat16" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
                dtype = "float16"          # e.g. T4: no bf16 -> fp16 (recorded in self.name)
            import transformers
            major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
            # `dtype` from transformers 4.56; older versions would silently ignore it and load fp32
            mkw["dtype" if (major, minor) >= (4, 56) else "torch_dtype"] = getattr(torch, dtype)
        self.dtype_used = dtype
        self.dtype_verified = None
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **mkw).eval()
        # resolved commit of the weights actually loaded (bound into the checkpoint fingerprint)
        self.resolved_revision = getattr(self.model.config, "_commit_hash", None) or (
            revision if isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision) else None)
        if not load_in_4bit:
            got = str(next(self.model.parameters()).dtype).replace("torch.", "")
            if got != dtype:
                raise RuntimeError(f"model loaded as {got}, expected {dtype}")
            self.dtype_verified = got
        self.enable_thinking = enable_thinking
        self.mnt = {"profile": max_new_tokens_profile, "decision": max_new_tokens_decision}
        self.temperature, self.top_p, self.batch_size = temperature, top_p, batch_size
        self.yes_ids = self._first_ids(["YES", " YES", "Yes"])
        self.no_ids = self._first_ids(["NO", " NO", "No"])

    # The model's own generation_config may carry other sampling defaults (Qwen3: top_k=20, T=0.6). Every
    # sampling knob is therefore passed explicitly, so the decoding is exactly the declared one (PROTOCOL D13).
    def _sampling_kwargs(self) -> dict:
        return dict(do_sample=True, temperature=self.temperature, top_p=self.top_p, top_k=0, min_p=None,
                    typical_p=1.0, repetition_penalty=1.0, num_beams=1)

    def model_identity(self) -> dict:
        return {"model_id": self.model_id, "requested_revision": self.revision,
                "resolved_revision": getattr(self, "resolved_revision", None),
                "dtype_verified": getattr(self, "dtype_verified", None)}

    def decoding_params(self) -> dict:
        return {"dtype_used": getattr(self, "dtype_used", None), "max_new_tokens": self.mnt,
                "enable_thinking": self.enable_thinking, "batch_size": self.batch_size,
                "sampling": self._sampling_kwargs(), "p_yes_source": "raw first-step logits (before warping)"}

    def _first_ids(self, words):
        return sorted({self.tok.encode(w, add_special_tokens=False)[0] for w in words})

    def _render(self, msgs):
        kw = {"tokenize": False, "add_generation_prompt": True}
        try:
            return self.tok.apply_chat_template(msgs, enable_thinking=self.enable_thinking, **kw)
        except TypeError:
            return self.tok.apply_chat_template(msgs, **kw)

    def generate(self, messages_list, seeds, kind, **_):
        torch = self.torch
        out = []
        for b in range(0, len(messages_list), self.batch_size):
            msgs_b, seeds_b = messages_list[b:b + self.batch_size], seeds[b:b + self.batch_size]
            texts = [self._render(m) for m in msgs_b]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            torch.manual_seed(derive_seed("batch", *seeds_b))
            t0 = time.time()
            with torch.no_grad():
                g = self.model.generate(**enc, **self._sampling_kwargs(), max_new_tokens=self.mnt[kind],
                                        return_dict_in_generate=True, output_logits=(kind == "decision"),
                                        pad_token_id=self.tok.pad_token_id)
            dt = time.time() - t0
            new = g.sequences[:, enc["input_ids"].shape[1]:]
            p_yes = [None] * len(msgs_b)
            first = getattr(g, "logits", None)      # raw logits: top-p/temperature warping not applied
            if kind == "decision" and first:
                pr = torch.softmax(first[0].float(), dim=-1)
                py, pn = pr[:, self.yes_ids].sum(-1), pr[:, self.no_ids].sum(-1)
                p_yes = (py / (py + pn).clamp_min(1e-12)).tolist()
            for i in range(len(msgs_b)):
                n_out = int((new[i] != self.tok.pad_token_id).sum())
                out.append(GenResult(text=self.tok.decode(new[i], skip_special_tokens=True), p_yes=p_yes[i],
                                     n_in=int(enc["attention_mask"][i].sum()), n_out=n_out,
                                     seconds=dt / len(msgs_b)))
        return out


class VLLMBackend:
    """Same model, commit, precision, prompts and sampling settings as TransformersBackend, run with vLLM.

    Why: all K profile requests of one (n, rep, gen) share one prompt. vLLM computes that prompt once (prefix cache)
    and batches dynamically. Each request has its own seed. Text is not bit-identical to the transformers backend,
    so the engine and its version are part of the checkpoint fingerprint and the two can never mix.
    """
    is_mock = False
    TOP_LOGPROBS = 20

    def __init__(self, model_id: str, revision: str, dtype: str = "bfloat16", enable_thinking: bool = False,
                 max_new_tokens_profile: int = 256, max_new_tokens_decision: int = 4, temperature: float = 1.0,
                 top_p: float = 0.95, max_model_len: int = 12000, gpu_memory_utilization: float = 0.92):
        if not re.fullmatch(r"[0-9a-f]{40}", str(revision or "")):
            raise ValueError("VLLMBackend needs a 40-hex model commit")
        import vllm
        self._vllm = vllm
        self.model_id, self.revision, self.name = model_id, revision, f"{model_id}@{revision}"
        self.dtype_used, self.enable_thinking = dtype, enable_thinking
        self.mnt = {"profile": max_new_tokens_profile, "decision": max_new_tokens_decision}
        self.temperature, self.top_p = temperature, top_p
        self.engine = {"name": "vllm", "version": vllm.__version__, "max_model_len": max_model_len}
        self.llm = vllm.LLM(model=model_id, revision=revision, tokenizer_revision=revision, dtype=dtype,
                            max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                            enable_prefix_caching=True, seed=0)
        mc = getattr(self.llm, "model_config", None) or self.llm.llm_engine.model_config
        self.dtype_verified = str(mc.dtype).replace("torch.", "")
        if self.dtype_verified != dtype:
            raise RuntimeError(f"model loaded as {self.dtype_verified}, expected {dtype}")
        self.resolved_revision = getattr(mc.hf_config, "_commit_hash", None) or mc.revision
        self.tok = self.llm.get_tokenizer()
        ids = lambda ws: sorted({self.tok.encode(w, add_special_tokens=False)[0] for w in ws})
        self.yes_ids, self.no_ids = ids(["YES", " YES", "Yes"]), ids(["NO", " NO", "No"])

    def _sampling_kwargs(self) -> dict:          # top_k = 0 means "all tokens" in vLLM, as in transformers
        return dict(temperature=self.temperature, top_p=self.top_p, top_k=0, min_p=0.0, repetition_penalty=1.0)

    def model_identity(self) -> dict:
        return {"model_id": self.model_id, "requested_revision": self.revision,
                "resolved_revision": self.resolved_revision, "dtype_verified": self.dtype_verified}

    def decoding_params(self) -> dict:
        return {"engine": self.engine, "dtype_used": self.dtype_used, "max_new_tokens": self.mnt,
                "enable_thinking": self.enable_thinking, "sampling": self._sampling_kwargs(),
                "p_yes_source": f"first-step top-{self.TOP_LOGPROBS} logprobs (stored only, not used in estimates)"}

    def _p_yes(self, completion) -> float | None:
        if not completion.logprobs:
            return None
        lp = {int(t): float(np.exp(v.logprob)) for t, v in completion.logprobs[0].items()}
        y, n = sum(lp.get(t, 0.0) for t in self.yes_ids), sum(lp.get(t, 0.0) for t in self.no_ids)
        return y / (y + n) if y + n > 0 else None

    def generate(self, messages_list, seeds, kind, **_):
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=self.enable_thinking) for m in messages_list]
        extra = {"logprobs": self.TOP_LOGPROBS} if kind == "decision" else {}
        sp = [self._vllm.SamplingParams(max_tokens=self.mnt[kind], seed=int(s), **self._sampling_kwargs(), **extra)
              for s in seeds]
        t0 = time.time()
        outs = self.llm.generate(texts, sp, use_tqdm=False)
        dt = (time.time() - t0) / max(1, len(texts))
        if len(outs) != len(texts):
            raise RuntimeError("vLLM returned a different number of outputs")
        return [GenResult(text=o.outputs[0].text, p_yes=self._p_yes(o.outputs[0]), n_in=len(o.prompt_token_ids),
                          n_out=len(o.outputs[0].token_ids), seconds=dt) for o in outs]
