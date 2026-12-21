"""Command line: python -m scr.cli {audit,prepare,baselines,pilot,report} --config ... --data-dir ...

Every command writes machine-readable outputs under --out and appends to logs/run_log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

from . import data as D
from .evaluate import summarize
from .pipeline import RunConfig, run_baselines, run_llm
from .prepare import DOC_PRODUCTS, build_context
from .utils import atomic_write_json, setup_logging


def _bundle(args):
    raw = Path(args.data_dir)
    man_path = raw / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else D.manifest_from_local(raw)
    return D.load_bundle(man)


def _log(out: Path, rec: dict):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "run_log.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def cmd_audit(args, cfg):
    b = _bundle(args)
    rep = D.run_structural_audit(b, pd.read_csv(DOC_PRODUCTS))
    out = Path(args.out)
    atomic_write_json(out / "audit_structural.json", rep)
    if args.expect_external:
        chk = D.check_external(rep)
        chk.to_csv(out / "external_checks.csv", index=False)
        print(chk.to_string())
        if not chk["pass"].all() and args.strict:
            sys.exit(2)
    return rep


def cmd_prepare(args, cfg):
    b = _bundle(args)
    ctx, status = build_context(b, cfg, args.data_dir, args.unlock_file)
    atomic_write_json(Path(args.out) / "prepare_status.json", status)
    D.check_external_prepare(status, ctx.lock, cfg, b.manifest.get("revision")).to_csv(
        Path(args.out) / "external_prepare_checks.csv", index=False)       # report-only
    return ctx, status


def cmd_price_attribution(args, cfg):
    """DEV-ONLY DIAGNOSTIC: descriptive comparison of candidate price strings.
    Never enables E2; output column is 'diagnostic_favoured'."""
    from . import parse
    b = _bundle(args)
    ctx, status = build_context(b, cfg, args.data_dir, args.unlock_file)
    # y_long is keyed by canonical Table A4 item (remap_answers); token keys are A4 rows too.
    if not ctx.gate_open:
        raise SystemExit("answer gate closed (dev linkage unverified): price attribution not run")
    items = set(ctx.lock["products"]["dev_products"])
    yl = ctx.guard.outcomes(ctx.y_long, {"dev_frame", "dev_truth"}, items)
    cells = {"w4_randDollarsString_test": parse.price_cells(b.raw_w4, "randDollarsString_test")[0],
             "w4_randDollarsString(=W3)": parse.price_cells(b.raw_w4, "randDollarsString")[0]}
    out = D.price_attribution_test(yl, cells)
    out.to_csv(Path(args.out) / "dev_price_attribution.csv", index=False)
    print(out.to_string())
    return out


def cmd_baselines(args, cfg):
    ctx, status = cmd_prepare(args, cfg)
    d = cfg["design"]
    items = tuple(ctx.lock["products"]["dev_products"])
    rc = RunConfig(role="dev", ns=tuple(args.ns or d["ns"]), reps=args.reps or d["reps"], items=items,
                   base_seed=d["base_seed"], shrink_fixed=tuple(d["baselines"]["shrink_fixed"]),
                   shrink_dev_k=d["baselines"]["shrink_dev_k"], gens=1)
    t0 = time.time()
    res = run_baselines(ctx, rc)
    overall, per, report = summarize(res)
    out = Path(args.out)
    atomic_write_json(out / "dev_baseline_validation.json", report)
    res.to_csv(out / "dev_baseline_estimates.csv", index=False)
    from .pipeline import frame_truth_gap
    frame_truth_gap(ctx, "dev", list(items)).to_csv(out / "dev_frame_vs_truth_gap.csv", index=False)
    overall.to_csv(out / "dev_baseline_summary.csv", index=False)
    per.to_csv(out / "dev_baseline_per_product.csv", index=False)
    _log(out, {"cmd": "baselines", "seconds": time.time() - t0, "rows": len(res)})
    print(overall.to_string())


def _nvidia_smi() -> str | None:
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or None
    except Exception:                                   # noqa: BLE001
        return None


def cmd_pilot(args, cfg):
    ctx, status = cmd_prepare(args, cfg)
    p, d = cfg["pilot"], cfg["design"]
    items = tuple(ctx.lock["products"]["dev_products"][:p["n_items"]])
    rc = RunConfig(role="dev", ns=tuple(p["ns"]), reps=p["reps"], items=items, K=p["K"],
                   base_seed=d["base_seed"], ckpt_dir=args.ckpt_dir, gens=args.gens,
                   combo_lambdas=tuple(d["combo_lambda_grid"]))
    if args.backend == "mock":
        from .backends import MockBackend
        be, slug = MockBackend(fail_after=args.fail_after), "mock-v1"
    else:
        if not args.allow_real_llm:
            raise SystemExit("real-LLM pilot refused: pass --allow-real-llm AND a complete PILOT_APPROVAL.json")
        # same strict gate as the notebook, BEFORE any model is loaded
        from .guard import pilot_approval_problems, pilot_runtime_problems
        ap = Path(args.approval or Path(args.data_dir) / "PILOT_APPROVAL.json")
        rec = json.loads(ap.read_text()) if ap.exists() else None
        probs = pilot_approval_problems(rec, ctx.lock, {**status, "gpu": _nvidia_smi(), "data_mode": "hub"})
        if probs:
            raise SystemExit("real-LLM pilot blocked: " + "; ".join(probs))
        from .backends import TransformersBackend
        m = cfg["models"]["primary"]
        be = TransformersBackend(rec["model_id"], rec["model_revision"], rec["dtype"], False,
                                 m["enable_thinking"], m["max_new_tokens_profile"], m["max_new_tokens_decision"],
                                 m["temperature"], m["top_p"], args.batch_size)
        rp = pilot_runtime_problems(rec, be)
        if rp:
            raise SystemExit("real-LLM pilot blocked after load (no generation done): " + "; ".join(rp))
        slug = rec["model_id"].replace("/", "__") + "@" + rec["model_revision"][:10]
    t0 = time.time()
    est, diag, timing = run_llm(ctx, rc, be, slug)
    base = run_baselines(ctx, rc)
    overall, per, report = summarize(pd.concat([base, est], ignore_index=True))
    out = Path(args.out)
    est.to_csv(out / f"pilot_{slug}_estimates.csv", index=False)
    diag.to_csv(out / f"pilot_{slug}_diagnostics.csv", index=False)
    overall.to_csv(out / f"pilot_{slug}_summary.csv", index=False)
    atomic_write_json(out / f"pilot_{slug}_validation.json", report)
    timing["wall_seconds"] = time.time() - t0
    timing["backend_is_mock"] = getattr(be, "is_mock", False)
    atomic_write_json(out / f"pilot_{slug}_timing.json", timing)
    _log(out, {"cmd": "pilot", "backend": slug, **timing})
    print(overall.to_string())
    print(diag.to_string())


def cmd_main_dev(args, cfg):
    """MAIN dev run (real LLM, dev only): main design plus the gens = 2 sub-design. Needs MAIN_DEV_APPROVAL.json
    (see guard.main_dev_run_problems for the two routes). Checkpointed: re-running continues where it stopped."""
    from .guard import main_dev_run_problems, pilot_runtime_problems
    ctx, status = cmd_prepare(args, cfg)
    dd, d, m, out = Path(args.data_dir), cfg["design"], cfg["models"]["primary"], Path(args.out)
    read = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    rec = read(Path(args.approval or dd / "MAIN_DEV_APPROVAL.json"))
    probs = main_dev_run_problems(rec, ctx.lock, {**status, "gpu": _nvidia_smi(), "data_mode": "hub"},
                                  read(dd / "protocol_freeze.json"), args.protocol)
    if probs:
        raise SystemExit("main dev run blocked: " + "; ".join(probs))
    a = (rec["model_id"], rec["model_revision"], rec["dtype"])
    b = (m["enable_thinking"], m["max_new_tokens_profile"], m["max_new_tokens_decision"], m["temperature"], m["top_p"])
    from . import backends as B
    be = B.VLLMBackend(*a, *b) if rec["engine"] == "vllm" else B.TransformersBackend(*a, False, *b, args.batch_size)
    rp = pilot_runtime_problems(rec, be)
    if rp:
        raise SystemExit("main dev run blocked after load (no generation done): " + "; ".join(rp))
    slug = a[0].replace("/", "__") + "@" + a[1][:10]
    items = tuple(ctx.lock["products"]["dev_products"])
    common = dict(role="dev", items=items, K=d["K"], base_seed=d["base_seed"], ckpt_dir=args.ckpt_dir,
                  combo_lambdas=tuple(d["combo_lambda_grid"]), shrink_fixed=tuple(d["baselines"]["shrink_fixed"]),
                  shrink_dev_k=d["baselines"]["shrink_dev_k"], batch_items=512 if rec["engine"] == "vllm" else args.batch_size)
    for tag, rc in (("main", RunConfig(ns=tuple(d["ns"]), reps=d["reps"], gens=1, **common)),
                    ("gens2", RunConfig(ns=(5, 20), reps=10, gens=2, **common))):
        t0 = time.time()
        est, diag, timing = run_llm(ctx, rc, be, slug)
        est.to_csv(out / f"dev_{tag}_llm_estimates.csv", index=False)
        diag.to_csv(out / f"dev_{tag}_llm_diagnostics.csv", index=False)
        if tag == "main":
            run_baselines(ctx, rc).to_csv(out / "dev_main_baselines.csv", index=False)
        timing.update(wall_seconds=time.time() - t0, engine=rec["engine"], decoding=be.decoding_params())
        atomic_write_json(out / f"dev_{tag}_timing.json", timing)
        _log(out, {"cmd": "main-dev", "part": tag, "backend": slug, "wall_seconds": timing["wall_seconds"]})


TEST_DESIGN = {"ns": [3, 5, 10, 20, 50], "reps": 30, "K": 100}      # PROTOCOL v1.7 §7c item 1


def _v17_baseline_cfg(d: dict, role: str, items, ns, reps) -> RunConfig:
    return RunConfig(role=role, ns=tuple(ns), reps=reps, items=tuple(items), base_seed=d["base_seed"],
                     shrink_fixed=tuple(d["baselines"]["shrink_fixed"]), shrink_dev_k=d["baselines"]["shrink_dev_k"],
                     gens=1, ml_priors=tuple(d.get("ml_priors", ("xgb", "logit"))), devprior_k_grid=True)


def cmd_baselines_v17(args, cfg):
    """CPU only. Dev baselines of the main design with the v1.7 secondary arms (ML priors, dev prior on the k grid).
    Needed to tune k for those arms on dev before the test stage. Reads dev outcomes only."""
    ctx, status = cmd_prepare(args, cfg)
    d, out = cfg["design"], Path(args.out)
    rc = _v17_baseline_cfg(d, "dev", ctx.lock["products"]["dev_products"], args.ns or d["ns"], args.reps or d["reps"])
    t0 = time.time()
    res = run_baselines(ctx, rc)
    res.to_csv(out / "dev_v17_baselines.csv", index=False)
    _log(out, {"cmd": "baselines-v17", "seconds": time.time() - t0, "rows": len(res)})
    print(res.groupby(["n", "method"]).size().unstack(0).to_string())


def cmd_main_test(args, cfg):
    """MAIN TEST run (real LLM, test roles x test products): the same design as the main dev run plus the gens = 2
    sub-design, and the test baselines with the v1.7 arms. Needs MAIN_TEST_APPROVAL.json, protocol_freeze.json and a
    valid UNLOCK_TEST.json (guard.main_test_run_problems). Checkpointed: re-running continues where it stopped."""
    from .guard import main_test_run_problems, pilot_runtime_problems
    dd, d, m, out = Path(args.data_dir), cfg["design"], cfg["models"]["primary"], Path(args.out)
    args.unlock_file = args.unlock_file or str(dd / "UNLOCK_TEST.json")
    ctx, status = cmd_prepare(args, cfg)
    read = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    rec = read(Path(args.approval or dd / "MAIN_TEST_APPROVAL.json"))
    probs = main_test_run_problems(rec, ctx.lock, {**status, "gpu": _nvidia_smi(), "data_mode": "hub"},
                                   read(dd / "protocol_freeze.json"), args.protocol)
    # data_mode "hub" is not trusted blindly: pilot_approval_problems also requires the prepare status provenance
    # (repo, revision, resolved sha) to be the pinned Hub revision, so uploaded or fixture data are refused.
    if probs:
        raise SystemExit("main test run blocked: " + "; ".join(probs))
    items = tuple(ctx.lock["products"]["test_products"])
    if any(d.get(k) != v for k, v in TEST_DESIGN.items()):
        raise SystemExit(f"main test run blocked: design differs from PROTOCOL v1.7 §7c {TEST_DESIGN}")
    a = (rec["model_id"], rec["model_revision"], rec["dtype"])
    b = (m["enable_thinking"], m["max_new_tokens_profile"], m["max_new_tokens_decision"], m["temperature"], m["top_p"])
    from . import backends as B
    be = B.VLLMBackend(*a, *b) if rec["engine"] == "vllm" else B.TransformersBackend(*a, False, *b, args.batch_size)
    rp = pilot_runtime_problems(rec, be)
    if rp:
        raise SystemExit("main test run blocked after load (no generation done): " + "; ".join(rp))
    t0 = time.time()                    # test outcomes are read only after every pre- and post-load check passed
    run_baselines(ctx, _v17_baseline_cfg(d, "test", items, d["ns"], d["reps"])).to_csv(out / "test_main_baselines.csv", index=False)
    _log(out, {"cmd": "main-test", "part": "baselines", "seconds": time.time() - t0})
    slug = a[0].replace("/", "__") + "@" + a[1][:10]
    common = dict(role="test", items=items, K=d["K"], base_seed=d["base_seed"], ckpt_dir=args.ckpt_dir,
                  combo_lambdas=tuple(d["combo_lambda_grid"]), shrink_fixed=tuple(d["baselines"]["shrink_fixed"]),
                  shrink_dev_k=d["baselines"]["shrink_dev_k"], batch_items=512 if rec["engine"] == "vllm" else args.batch_size)
    for tag, rc in (("main", RunConfig(ns=tuple(d["ns"]), reps=d["reps"], gens=1, **common)),
                    ("gens2", RunConfig(ns=(5, 20), reps=10, gens=2, **common))):
        t0 = time.time()
        est, diag, timing = run_llm(ctx, rc, be, slug)
        est.to_csv(out / f"test_{tag}_llm_estimates.csv", index=False)
        diag.to_csv(out / f"test_{tag}_llm_diagnostics.csv", index=False)
        timing.update(wall_seconds=time.time() - t0, engine=rec["engine"], decoding=be.decoding_params())
        atomic_write_json(out / f"test_{tag}_timing.json", timing)
        _log(out, {"cmd": "main-test", "part": tag, "backend": slug, "wall_seconds": timing["wall_seconds"]})


def cmd_budget(args, cfg):
    """GPU-hour table from a MEASURED pilot timing JSON (planning only)."""
    from .costing import budget_table
    t = json.loads(Path(args.timing).read_text())
    d = cfg["design"]
    tab = budget_table(t, d, cfg["n_dev_products"], cfg["n_test_products"], safety=args.safety,
                       gens2_subdesign={"ns": [5, 20], "reps": 10}, load_hours_per_model=t.get("model_load_seconds", 0) / 3600)
    tab.to_csv(Path(args.out) / "budget_gpu_hours.csv", index=False)
    print(tab.round(2).to_string())
    if tab["source_is_mock"].any():
        print("NOTE: timing comes from the MockBackend: numbers are a software check, not a budget.")


def cmd_report(args, cfg):
    """Tables + figures from saved estimates CSV(s)."""
    from .report import write_all
    res = pd.concat([pd.read_csv(p) for p in args.results], ignore_index=True)
    diag = pd.read_csv(args.diag) if args.diag else None
    print(write_all(res, args.out, args.label, args.focus, diag))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scr")
    ap.add_argument("cmd", choices=["audit", "prepare", "price-attribution", "baselines", "baselines-v17", "pilot", "main-dev", "main-test", "budget", "report"])
    ap.add_argument("--config", default="configs/experiment_v1.yaml")
    ap.add_argument("--data-dir", default=None, help="required for audit/prepare/price-attribution/baselines/pilot")
    ap.add_argument("--timing", help="budget: pilot timing JSON")
    ap.add_argument("--safety", type=float, default=1.3)
    ap.add_argument("--results", nargs="*", help="report: estimates CSV files")
    ap.add_argument("--diag", default=None)
    ap.add_argument("--label", default="UNLABELLED")
    ap.add_argument("--focus", nargs="*", default=["ai_only_B0", "combo_B0_l0.25", "synthcorr_B0", "shrink_fixed", "shrink_devprior"])
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--unlock-file", default=None)
    ap.add_argument("--expect-external", action="store_true", help="assert coordinator's aggregate numbers")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--ns", type=int, nargs="*")
    ap.add_argument("--reps", type=int)
    ap.add_argument("--backend", choices=["mock", "hf"], default="mock")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--gens", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--fail-after", type=int, default=None)
    ap.add_argument("--allow-real-llm", action="store_true", help="only after author approval")
    ap.add_argument("--protocol", default="docs/PROTOCOL.md", help="main-dev/main-test: the frozen protocol file (not in this repository)")
    ap.add_argument("--approval", default=None, help="PILOT_APPROVAL.json (default: <data-dir>/PILOT_APPROVAL.json)")
    args = ap.parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    setup_logging(Path(args.out) / "scr.log")
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.cmd not in ("budget", "report") and not args.data_dir:
        ap.error("--data-dir is required for this command")
    {"budget": cmd_budget, "report": cmd_report, "audit": cmd_audit, "prepare": cmd_prepare, "price-attribution": cmd_price_attribution,
     "baselines": cmd_baselines, "baselines-v17": cmd_baselines_v17, "pilot": cmd_pilot, "main-dev": cmd_main_dev,
     "main-test": cmd_main_test}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
