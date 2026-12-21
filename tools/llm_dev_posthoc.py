"""POST-HOC diagnostics of the MAIN LLM dev run, written AFTER its results were read (18 Dec 2026). Exploratory:
they help to explain the result and rule out a parsing error. They change no estimate and no decision rule.

  python tools/llm_dev_posthoc.py CKPT_DIR OUT.json [DATA_DIR CONFIG]     (aggregate numbers only)
With DATA_DIR, the demographic make-up of the dev_frame people is added (profiles only, no purchase answers).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIELDS = ("sex", "age_group", "race_origin", "education", "family_income", "party", "political_views", "employment",
          "marital_status", "religion", "region")


def load(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def decisions(rows: list[dict], regular: dict[int, float]) -> dict:
    d = pd.DataFrame([{**r["meta"], "y": r["value"], "p": r["p_yes"], "status": r["status"]} for r in rows])
    d = d[(d["gen"] == 0) & (d["status"] == "ok")].copy()
    d["level"] = (d["price_cents"] / (100 * d["item"].map(regular)) * 5).round().astype(int) * 20
    out = {"rows": len(d), "who": d["who"].value_counts().to_dict()}
    out["yes_by_level"] = {w: {int(k): round(float(v), 4) for k, v in g.groupby(["item", "level"])["y"].mean().groupby("level").mean().items()}
                           for w, g in d.groupby("who")}
    out["yes_by_item_free_regular_double"] = {w: {int(j): [round(float(q.loc[q["level"] == L, "y"].mean()), 4) for L in (0, 100, 200)]
                                                  for j, q in g.groupby("item")} for w, g in d.groupby("who")}
    q = d[d["p"].notna()]
    out["p_yes_check"] = {"rows_with_p": len(q), "mean_y": float(q["y"].mean()), "mean_p": float(q["p"].mean()),
                          "share_p_in_0.05_0.95": float(q["p"].between(.05, .95).mean()),
                          "yes_rate_when_p_below_0.05": float(q.loc[q["p"] < .05, "y"].mean()),
                          "yes_rate_when_p_above_0.95": float(q.loc[q["p"] > .95, "y"].mean())}
    return out


def shares(ps: list[dict]) -> dict:
    return {f: {k: round(c / len(ps), 4) for k, c in collections.Counter(str(p[f]) for p in ps).most_common(5)} for f in FIELDS}


def main() -> None:
    ck, out = Path(sys.argv[1]), Path(sys.argv[2])
    reg = pd.read_csv(ROOT / "configs/tableA4_products.csv").set_index("a4_row")["regular_price"].to_dict()
    dec, pro = load(next(ck.rglob("decisions.jsonl"))), load(next(ck.rglob("profiles.jsonl")))
    r = {"label": "EXPLORATORY, post hoc", "decisions": decisions(dec, reg)}
    g0 = [p for p in pro if p["meta"]["gen"] == 0]
    r["profile_status_by_n"] = {n: dict(collections.Counter(p["status"] for p in g0 if p["meta"]["n"] == n).most_common(6))
                                for n in sorted({p["meta"]["n"] for p in g0})}
    r["synthetic_shares"] = shares([p["value"] for p in g0 if p["status"] == "ok"])
    if len(sys.argv) > 4:
        import yaml
        from scr.cli import _bundle
        from scr.pipeline import complete_frame
        from scr.prepare import build_context
        import argparse
        cfg = yaml.safe_load(open(sys.argv[4], encoding="utf-8"))
        ctx, _ = build_context(_bundle(argparse.Namespace(data_dir=sys.argv[3])), cfg, sys.argv[3])
        fr = complete_frame(ctx, "dev_frame", list(ctx.lock["products"]["dev_products"]))
        r["real_dev_frame_people"] = len(fr)
        r["real_dev_frame_shares"] = shares([ctx.profiles.loc[p] for p in fr])
    out.write_text(json.dumps(r, default=float), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
