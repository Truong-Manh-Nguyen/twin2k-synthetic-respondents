"""Experiment runner: paired samples -> baselines -> optional LLM arms -> estimates.

* Items are canonical Table A4 rows; product text comes from Table A4 only (never rendered prices).
* Runs require ``ctx.gate_open``, which confirms that development
  answer linkage has been verified.
* For each (role, n, rep), all methods, models, branches and products
  use the same real sample S.
* Price seeds are common across models/branches: derive_seed(base, 'price', role, n, rep, gen, slot, item).
* Profile handling (pre-specified): invalid after max_attempts -> dropped and counted;
  exact copies of a real sample profile -> excluded from estimates and counted; K_valid recorded;
  K_valid == 0 -> ai_only NaN (failure), combo falls back to sample mean (flagged), synthcorr NaN.
* Logs are minimised: real profiles are never written. For a failed parse only the
  failure category, the text length and a 12-character hash are stored, never the model text.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import estimators as E
from . import prompts as P
from .checkpoint import JsonlStore
from .guard import OutcomeGuard
from .profiles import profile_key, profile_to_text
from .splits import sample_pids
from .utils import derive_seed, stable_hash


class GateClosedError(RuntimeError):
    pass


@dataclass
class RunConfig:
    role: str = "dev"
    ns: tuple[int, ...] = (5, 20)
    reps: int = 2
    items: tuple[int, ...] = ()
    K: int = 10
    gens: int = 1
    base_seed: int = 20261217
    max_attempts: int = 3
    branches: tuple[str, ...] = ("B0",)
    shrink_fixed: tuple[float, float] = (0.5, 2.0)
    shrink_dev_k: float = 10.0
    shrink_k_grid: tuple[float, ...] = (0.0, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
    combo_lambdas: tuple[float, ...] = (0.25,)
    ml_priors: tuple[str, ...] = ()          # v1.7 secondary arms: subset of mlprior.KINDS ("xgb", "logit")
    devprior_k_grid: bool = False            # v1.7: shrink_devprior on the shrink_k grid (equal tuning with the ML prior)
    ckpt_dir: str = "checkpoints"
    batch_items: int = 16


@dataclass
class Context:
    lock: dict
    guard: OutcomeGuard
    y_long: pd.DataFrame
    profiles: pd.DataFrame
    options: dict[str, list[str]]
    products: dict[int, dict]
    grid: dict[int, list[int]]
    grid_probs: dict[int, list[float]] = field(default_factory=dict)
    # price sensitivity (outcome-free, fixed in prepare): source name -> item -> probabilities over ctx.grid[item]
    alt_price_probs: dict[str, dict[int, list[float]]] = field(default_factory=dict)
    dev_prior: dict[int, float] = field(default_factory=dict)
    regular_price: dict[int, float] = field(default_factory=dict)   # Table A4 regular price (outcome-free; ML prior only)
    gate_open: bool = False
    fingerprint: dict = field(default_factory=dict)
    profiles_verified: bool = False          # every allowlisted field decoded against independent labels
    codes_complete: set = field(default_factory=set)   # pids with a non-empty code on every field


def role_names(role: str) -> tuple[str, str]:
    return f"{role}_frame", f"{role}_truth"


def _require_gate(ctx: Context, items):
    if not ctx.gate_open:
        raise GateClosedError("answer linkage not verified on dev: product-specific runs are blocked")
    missing = [j for j in items if j not in ctx.products]
    if missing:
        raise GateClosedError(f"no verified product text for items {missing}")


def complete_frame(ctx: Context, frame_role: str, items: list[int]) -> list[str]:
    yl = ctx.guard.outcomes(ctx.y_long, {frame_role}, set(items))
    wide = yl.pivot_table(index="pid", columns="item", values="y", aggfunc="first").reindex(columns=items)
    ok = wide.notna().all(axis=1)
    return sorted(set(ok.index[ok]) & ctx.codes_complete & set(ctx.lock["pids_by_role"][frame_role]))


def truths(ctx: Context, truth_role: str, items: list[int]) -> tuple[dict[int, float], dict[int, int]]:
    """Compute the mean of all verified, valid answers in the truth role,
    regardless of price status.

    The sampling frame includes complete cases only. PROTOCOL §4 documents
    the resulting difference between the two targets.
    """
    yl = ctx.guard.outcomes(ctx.y_long, {truth_role}, set(items)).dropna(subset=["y"])
    g = yl.groupby("item")["y"]
    return g.mean().to_dict(), g.size().to_dict()


def frame_truth_gap(ctx: Context, role: str, items: list[int]) -> pd.DataFrame:
    """Dev diagnostic for the defined target discrepancy: complete-case frame rate vs truth-role rate."""
    frame_role, truth_role = role_names(role)
    fr = complete_frame(ctx, frame_role, items)
    yl = ctx.guard.outcomes(ctx.y_long, {frame_role}, set(items))
    fm = yl[yl["pid"].isin(fr)].groupby("item")["y"].mean()
    tr, cnt = truths(ctx, truth_role, items)
    return pd.DataFrame({"item": items, "frame_complete_rate": [fm.get(j) for j in items], "n_frame": len(fr),
                         "truth_rate": [tr.get(j) for j in items], "n_truth": [cnt.get(j) for j in items]}
                        ).assign(frame_vs_truth_gap=lambda d: d["frame_complete_rate"] - d["truth_rate"])


def price_seed(cfg: RunConfig, n, rep, gen, slot, item) -> int:
    return derive_seed(cfg.base_seed, "price", cfg.role, n, rep, gen, slot, item)


def draw_price(ctx: Context, item: int, seed: int) -> int:
    rng = np.random.default_rng(seed)
    levels = ctx.grid[item]
    return int(levels[rng.choice(len(levels), p=ctx.grid_probs.get(item))])


def _sample(ctx, cfg, frame, n, rep):
    return sample_pids(frame, n, derive_seed(cfg.base_seed, "sample", cfg.role, n, rep))


# ---------------------------------------------------------------------------------------------
def run_baselines(ctx: Context, cfg: RunConfig) -> pd.DataFrame:
    items = list(cfg.items)
    _require_gate(ctx, items)
    frame_role, truth_role = role_names(cfg.role)
    frame = complete_frame(ctx, frame_role, items)
    tr, _ = truths(ctx, truth_role, items)
    yl = ctx.guard.outcomes(ctx.y_long, {frame_role}, set(items)).set_index(["pid", "item"])["y"]
    rows = []
    ml, eq_prior = {}, {}
    if cfg.devprior_k_grid:
        from .mlprior import dev_prior_equal
        eq_prior = dev_prior_equal(ctx, cfg.role, items)
    if cfg.ml_priors:
        from .mlprior import prior_table
        for kind in cfg.ml_priors:
            ml[kind] = prior_table(ctx, cfg.role, items, frame, kind, derive_seed(cfg.base_seed, "mlprior", cfg.role, kind))
    for n in cfg.ns:
        for rep in range(cfg.reps):
            S = _sample(ctx, cfg, frame, n, rep)
            sh = derive_seed(*S)
            for j in items:
                y = np.array([yl[(p, j)] for p in S], float)
                rng = np.random.default_rng(derive_seed(cfg.base_seed, "baseline_rng", cfg.role, n, rep, j))
                m0, k = cfg.shrink_fixed
                ests = {"sample_mean": (E.sample_mean(y), {}), "shrink_fixed": (E.beta_shrinkage(y, m0, k), {}),
                        "param_gen": (E.parametric_generator(y, 100, rng, m0, k), {}),
                        "bootstrap": (E.bootstrap_augment(y, 100, rng), {})}
                for kk in cfg.shrink_k_grid:      # equal-tuning non-LLM comparator
                    ests[f"shrink_k{kk:g}"] = (E.beta_shrinkage(y, 0.5, kk), {"param": kk})
                if j in ctx.dev_prior:
                    ests["shrink_devprior"] = (E.beta_shrinkage(y, ctx.dev_prior[j], cfg.shrink_dev_k), {})
                if cfg.devprior_k_grid:        # H3 reference: same training people as the ML prior (mlprior.dev_prior_equal)
                    if j not in eq_prior or not np.isfinite(eq_prior[j]):
                        raise ValueError(f"no equal-information dev prior for item {j}")
                    for kk in cfg.shrink_k_grid:
                        ests[f"devprior_k{kk:g}"] = (E.beta_shrinkage(y, eq_prior[j], kk), {"param": kk, "m0": eq_prior[j]})
                for kind, tab in ml.items():
                    m0 = float(np.mean([tab[(p, j)] for p in S]))
                    for kk in cfg.shrink_k_grid:
                        ests[f"{kind}prior_k{kk:g}"] = (E.beta_shrinkage(y, m0, kk), {"param": kk, "m0": m0})
                for m, (v, extra) in ests.items():
                    rows.append({"method": m, "model": "none", "branch": "none", "n": n, "rep": rep, "gen": 0,
                                 "item": j, "est": v, "truth": tr[j], "sample_hash": sh, **extra})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
def _gen_with_retries(backend, store: JsonlStore, jobs: list[dict], kind: str, parse_fn, max_attempts: int,
                      batch: int, timing: dict, redact=None) -> None:
    pending = [j for j in jobs if not store.has(j["key"])]
    for b in range(0, len(pending), batch):
        chunk = pending[b:b + batch]
        results: dict[str, dict] = {}
        todo = [(j, 0) for j in chunk]
        while todo:
            t0 = time.time()
            outs = backend.generate([j["messages"] for j, _ in todo],
                                    [derive_seed(j["key"], "attempt", a) for j, a in todo], kind)
            timing[f"{kind}_seconds"] = timing.get(f"{kind}_seconds", 0.0) + (time.time() - t0)
            timing[f"{kind}_calls"] = timing.get(f"{kind}_calls", 0) + len(todo)
            timing[f"{kind}_tokens_in"] = timing.get(f"{kind}_tokens_in", 0) + sum(o.n_in for o in outs)
            timing[f"{kind}_tokens_out"] = timing.get(f"{kind}_tokens_out", 0) + sum(o.n_out for o in outs)
            nxt = []
            for (j, a), o in zip(todo, outs):
                val, st = parse_fn(o.text)
                r = results.setdefault(j["key"], {"key": j["key"], "meta": j["meta"], "attempts": 0,
                                                  "n_in": 0, "n_out": 0, "failed_raw": []})
                r["attempts"] = a + 1
                r["n_in"] += o.n_in
                r["n_out"] += o.n_out
                r["p_yes"] = o.p_yes
                if st == "ok":
                    r["status"], r["value"] = "ok", val
                else:
                    # never store model text (it may echo real profiles): category, length, digest only
                    r["failed_raw"].append({"status": st, "chars": len(o.text), "sha256_12": stable_hash(o.text)[:12]})
                    if a + 1 < max_attempts:
                        nxt.append((j, a + 1))
                    else:
                        r["status"], r["value"] = f"invalid:{st}", None
            todo = nxt
        recs = [results[j["key"]] for j in chunk]
        if redact is not None:
            recs = [redact(r) for r in recs]
        timing[f"{kind}_new_records"] = timing.get(f"{kind}_new_records", 0) + store.append_many(recs)


class ProfilesUnverifiedError(RuntimeError):
    pass


def run_llm(ctx: Context, cfg: RunConfig, backend, model_slug: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    items = list(cfg.items)
    _require_gate(ctx, items)
    if not ctx.profiles_verified:
        raise ProfilesUnverifiedError("demographic decoding not verified against independent W1 labels")
    frame_role, truth_role = role_names(cfg.role)
    frame = complete_frame(ctx, frame_role, items)
    tr, _ = truths(ctx, truth_role, items)
    yl = ctx.guard.outcomes(ctx.y_long, {frame_role}, set(items)).set_index(["pid", "item"])["y"]
    ident = getattr(backend, "model_identity", lambda: {})()
    if not getattr(backend, "is_mock", False) and not ident.get("resolved_revision"):
        raise RuntimeError("real backend without a resolved model revision: refusing to checkpoint (mixing risk)")
    fp = dict(ctx.fingerprint, model=model_slug, model_identity=ident, prompt_version=P.PROMPT_VERSION, role=cfg.role,
              base_seed=cfg.base_seed, K=cfg.K, max_attempts=cfg.max_attempts,
              decoding=stable_hash(getattr(backend, "decoding_params", lambda: {})()))
    root = Path(cfg.ckpt_dir) / model_slug / P.PROMPT_VERSION / cfg.role
    prof_store = JsonlStore(root / "profiles.jsonl", fp)
    dec_store = JsonlStore(root / "decisions.jsonl", fp)
    timing: dict = {"store_repairs": prof_store.repairs + dec_store.repairs}
    opts = ctx.options
    parse_prof = lambda t: P.parse_profile(t, opts)
    parse_dec = lambda t: (lambda v: (v, "ok" if v is not None else "unparsable"))(P.parse_decision(t))
    val = lambda rec: rec.get("value") if rec["status"] == "ok" else np.nan
    est_rows, diag_rows = [], []
    for n in cfg.ns:
        for rep in range(cfg.reps):
            S = _sample(ctx, cfg, frame, n, rep)
            sh = derive_seed(*S)
            real = [{k: (v if isinstance(v, str) else None) for k, v in ctx.profiles.loc[p].items()} for p in S]
            real_keys = {profile_key(p) for p in real}
            for gen in range(cfg.gens):
                base_key = f"{model_slug}|{P.PROMPT_VERSION}|{cfg.role}|n{n}|r{rep}|g{gen}"
                pj = [{"key": f"{base_key}|prof{k}", "meta": {"n": n, "rep": rep, "gen": gen, "k": k},
                       "messages": P.profile_messages(real, opts)} for k in range(cfg.K)]
                def _redact_copy(r, _real=real_keys):
                    # Never write an exact copy of a profile in S to disk because it is a real person's record.
                    if r.get("status") == "ok" and profile_key(r["value"]) in _real:
                        return {**r, "status": "copy_of_real", "value": None}
                    return r
                _gen_with_retries(backend, prof_store, pj, "profile", parse_prof, cfg.max_attempts, cfg.batch_items,
                                  timing, _redact_copy)
                synth_all = [(k, prof_store.records[j["key"]]) for k, j in enumerate(pj)]
                copies = [k for k, r in synth_all if r["status"] == "copy_of_real"]
                valid = [(k, r["value"]) for k, r in synth_all if r["status"] in ("ok", "copy_of_real")]
                used = [(k, r["value"]) for k, r in synth_all if r["status"] == "ok" and profile_key(r["value"]) not in real_keys]
                diag_rows.append({"model": model_slug, "n": n, "rep": rep, "gen": gen, "K": cfg.K,
                                  "valid_profiles": len(valid), "copies_excluded": len(copies), "K_used": len(used),
                                  "unique_used": len({profile_key(p) for _, p in used}),
                                  "mean_attempts": float(np.mean([r["attempts"] for _, r in synth_all])),
                                  **_diversity(real, [p for _, p in used])})
                for branch in cfg.branches:
                    for j in items:
                        y = np.array([yl[(p, j)] for p in S], float)
                        b1 = (n, int(y.sum())) if branch == "B1" else None
                        prod = ctx.products[j]
                        dj = []
                        for k, p in used:
                            price = draw_price(ctx, j, price_seed(cfg, n, rep, gen, f"s{k}", j))
                            dj.append({"key": f"{base_key}|prof{k}|item{j}|{branch}",
                                       "meta": {"n": n, "rep": rep, "gen": gen, "item": j, "branch": branch,
                                                "price_cents": price, "who": "synth", "k": k},
                                       "messages": P.decision_messages(profile_to_text(p), prod["category"], prod["name"], price, b1)})
                        rj = []
                        if branch == "B0":
                            for idx, p in enumerate(real):
                                price = draw_price(ctx, j, price_seed(cfg, n, rep, gen, f"r{idx}", j))
                                rj.append({"key": f"{base_key}|real{idx}|item{j}|B0",
                                           "meta": {"n": n, "rep": rep, "gen": gen, "item": j, "branch": branch,
                                                    "price_cents": price, "who": "real", "slot": idx},
                                           "messages": P.decision_messages(profile_to_text(p), prod["category"], prod["name"], price)})
                        _gen_with_retries(backend, dec_store, dj + rj, "decision", parse_dec, cfg.max_attempts, cfg.batch_items, timing)
                        d = np.array([val(dec_store.records[x["key"]]) for x in dj], float)
                        f = np.array([val(dec_store.records[x["key"]]) for x in rj], float) if rj else None
                        k_valid = int(np.isfinite(d).sum())
                        common = {"model": model_slug, "branch": branch, "n": n, "rep": rep, "gen": gen, "item": j,
                                  "truth": tr[j], "sample_hash": sh, "K_used": len(used), "K_valid": k_valid,
                                  "decision_invalid": int(len(dj) + len(rj) - k_valid - (int(np.isfinite(f).sum()) if f is not None else 0)),
                                  # v1.7: mean LLM answer for the n REAL profiles (PPI arm), read directly, never reconstructed
                                  "fbar_real": (float(np.nanmean(f)) if f is not None and np.isfinite(f).any() else np.nan),
                                  "n_real_valid": (int(np.isfinite(f).sum()) if f is not None else 0)}
                        est_rows.append({**common, "method": f"ai_only_{branch}", "est": E.ai_only(d), "fallback": k_valid == 0})
                        for lam in cfg.combo_lambdas:
                            v, fb = E.fixed_weight_combo(y, d, lam)
                            est_rows.append({**common, "method": f"combo_{branch}_l{lam:g}", "est": v, "param": lam, "fallback": fb})
                        if branch == "B0" and ctx.alt_price_probs:
                            # PRE-SPECIFIED price sensitivity (PROTOCOL §2): same decisions, reweighted from the
                            # drawing distribution to each outcome-free empirical candidate. No new model calls.
                            lv = ctx.grid[j]
                            p_draw = np.asarray(ctx.grid_probs.get(j) or [1 / len(lv)] * len(lv), float)
                            li = np.array([lv.index(x["meta"]["price_cents"]) for x in dj], int)
                            for src, probs in ctx.alt_price_probs.items():
                                pa = np.asarray(probs[j], float)
                                w = E.price_weights(li, p_draw, pa) if len(li) else np.array([])
                                dbar = E.reweighted_mean(d, w)
                                sens = {**common, "analysis": f"sensitivity_price:{src}",
                                        "alt_missing_mass": E.missing_alt_mass(li, d, pa)}
                                est_rows.append({**sens, "method": f"ai_only_B0@pw:{src}", "est": dbar, "fallback": k_valid == 0})
                                for lam in cfg.combo_lambdas:
                                    v, fb = (E.fixed_weight_combo(y, np.full(k_valid, dbar), lam) if k_valid
                                             else E.fixed_weight_combo(y, np.array([]), lam))
                                    est_rows.append({**sens, "method": f"combo_B0_l{lam:g}@pw:{src}", "est": v,
                                                     "param": lam, "fallback": fb})
                        if f is not None:
                            sc = E.synth_corrected(y, f, d)
                            est_rows.append({**common, "method": "synthcorr_B0", "est": sc["clipped"],
                                             "est_unclipped": sc["unclipped"], "clipped_flag": sc["clipped_flag"],
                                             "fallback": not np.isfinite(sc["clipped"])})
    timing.update(profiles_store_bytes=prof_store.size_bytes(), decisions_store_bytes=dec_store.size_bytes(),
                  n_profile_records=len(prof_store.records), n_decision_records=len(dec_store.records),
                  store_duplicates_on_load=prof_store.n_duplicates + dec_store.n_duplicates)
    return pd.DataFrame(est_rows), pd.DataFrame(diag_rows), timing


def _diversity(real: list[dict], synth: list[dict]) -> dict:
    def ent(ps, k):
        v = pd.Series([p.get(k) for p in ps]).value_counts(normalize=True)
        return float(-(v * np.log(v)).sum())
    if not synth:
        return {"entropy_real": np.nan, "entropy_synth": np.nan, "synth_pairwise_overlap": np.nan}
    keys = list(real[0].keys())
    ov = [np.mean([synth[a][k] == synth[b][k] for k in keys]) for a in range(len(synth)) for b in range(a + 1, len(synth))]
    return {"entropy_real": float(np.mean([ent(real, k) for k in keys])),
            "entropy_synth": float(np.mean([ent(synth, k) for k in keys])),
            "synth_pairwise_overlap": float(np.mean(ov)) if ov else np.nan}
