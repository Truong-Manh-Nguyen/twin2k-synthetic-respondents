"""Outcome-free product identity.

Facts (external CPU Colab audit, revision f883165a; not reproduced locally): QID9_k is the k-th
*displayed* question for that person. The rendered product text identifies the Table A4 product,
and agrees with k = A4 index in only 2,027/82,320 cells. Therefore NO static QID -> product mapping
is used anywhere (not even for E1).

Canonical item = Table A4 row (``a4_row`` 1..40; arXiv:2505.17479v1 Appendix A.8 Table A4, read at
full text). Mapping (pid, k) -> a4_row is built ONLY from the rendered product name in that person's
wave-4 question text (``wave4_Q_wave4_A`` QuestionText; Answers are never read). Rendered prices are
parsed for audit agreement only and are never used in prompts or estimates.
Equal regular prices (rows 4/34 $9.97, 10/29 $2.68, 14/15 $6.48) tie on price grids but not on names,
so name matching resolves them; grids are only a cross-check.
"""
from __future__ import annotations

import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

from . import parse

A4_PATH = Path(__file__).resolve().parents[2] / "configs" / "tableA4_products.csv"
MULTS = [Decimal(2 * k) / Decimal(10) for k in range(0, 11)]   # 0, .2, ..., 2.0
QID9_RE = re.compile(r"^QID9_(\d+)$")


def load_a4(path: str | Path = A4_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def a4_grid(ref: float) -> tuple[int, ...]:
    r = Decimal(str(ref))
    return tuple(int((r * m * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP)) for m in MULTS)


def _norm(s: str) -> str:
    s = (s or "").replace("’", "'").replace("‘", "'").lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


class A4Matcher:
    def __init__(self, a4: pd.DataFrame):
        self.a4 = a4
        self.by_name = {}
        for r in a4.itertuples():
            self.by_name.setdefault(_norm(r.product), []).append(int(r.a4_row))
        if any(len(v) > 1 for v in self.by_name.values()):
            raise ValueError("Table A4 product names are not unique")

    def match(self, name: str) -> list[int]:
        n = _norm(name)
        if n in self.by_name:
            return list(self.by_name[n])
        if len(n) >= 25:   # truncated rendering: unique prefix only
            return [v[0] for k, v in self.by_name.items() if k.startswith(n)]
        return []


def rendered_questions(blocks_json: str | list) -> dict[int, str]:
    """k -> QuestionText for QID9_k in one person's wave4_Q_wave4_A (Answers ignored)."""
    out: dict[int, str] = {}
    for q in parse.iter_questions(blocks_json):
        m = QID9_RE.match(str(q.get("QuestionID", "")))
        if m:
            k = int(m.group(1))
            if k in out:
                raise ValueError(f"QID9_{k} rendered twice")
            out[k] = str(q.get("QuestionText", ""))
    return out


def map_person(blocks_json: str | list, matcher: A4Matcher) -> tuple[pd.DataFrame, dict]:
    """Rows (k, a4_row, status, rendered_cents) and a person-level verdict."""
    rows = []
    for k, text in sorted(rendered_questions(blocks_json).items()):
        p = parse.parse_product_question_text(text) or {}
        hits = matcher.match(p.get("name", ""))
        st = "ok" if len(hits) == 1 else ("ambiguous" if hits else "no_match")
        rows.append({"k": k, "a4_row": hits[0] if len(hits) == 1 else None, "status": st,
                     "rendered_cents": parse.amount_to_cents(p["price"]) if p.get("price") else None})
    df = pd.DataFrame(rows, columns=["k", "a4_row", "status", "rendered_cents"])
    items = [r for r in df["a4_row"] if r is not None and r == r]
    verdict = {"n_questions": len(df), "all_ok": bool(len(df) and (df["status"] == "ok").all()),
               "positions_1_to_40": sorted(df["k"].tolist()) == list(range(1, parse.N_ITEMS + 1)),
               "distinct_items": len(set(items)) == len(items) == parse.N_ITEMS}
    verdict["verified"] = verdict["all_ok"] and verdict["positions_1_to_40"] and verdict["distinct_items"]
    return df, verdict


def build_canonical_map(blocks_by_pid: dict[str, str | list], a4: pd.DataFrame | None = None
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cells: pid,k,a4_row,status,rendered_cents,person_verified ; persons: pid + verdict)."""
    a4 = load_a4() if a4 is None else a4
    m = A4Matcher(a4)
    cells, persons = [], []
    for pid, blk in blocks_by_pid.items():
        df, v = map_person(blk, m)
        df.insert(0, "pid", str(pid))
        df["person_verified"] = v["verified"]
        cells.append(df)
        persons.append({"pid": str(pid), **v})
    c = pd.concat(cells, ignore_index=True) if cells else pd.DataFrame(
        columns=["pid", "k", "a4_row", "status", "rendered_cents", "person_verified"])
    return c, pd.DataFrame(persons)


def token_order(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per pid: whether the price string is one valid permutation of keys 1..40 (each once, 40 tokens),
    and the (order position k, key, cents) list for those rows."""
    rows = []
    for pid, s in zip(df["pid"], df[col]):
        toks, _ = parse.parse_price_tokens(s)
        keys = [t[1] for t in toks]
        perm = len(keys) == parse.N_ITEMS and sorted(keys) == list(range(1, parse.N_ITEMS + 1))
        for k, (_o, key, cents) in enumerate(toks, 1):
            rows.append({"pid": pid, "k": k, "key": key, "cents": cents, "valid_permutation": perm})
    return pd.DataFrame(rows)


def crosscheck_tokens(cells: pd.DataFrame, tok: pd.DataFrame) -> dict:
    """On valid-permutation rows: does the k-th token's key equal the rendered product (a4_row) at k?
    Key j is taken to denote A4 row j (checked separately by key_grid_check). Also reports rendered vs
    token price agreement (audit only)."""
    t = tok[tok["valid_permutation"]]
    j = cells.merge(t, on=["pid", "k"], how="inner")
    j = j[j["a4_row"].notna()]
    return {"persons": int(t["pid"].nunique()), "cells": int(len(j)),
            "key_equals_rendered_item": int((j["key"] == j["a4_row"].astype(int)).sum()),
            "price_equals_rendered_price": int((j["cents"] == j["rendered_cents"]).sum())}


def key_grid_check(cells_by_key: pd.DataFrame, a4: pd.DataFrame | None = None) -> pd.DataFrame:
    """For price-token key j: is its observed level set exactly A4 row j's grid? Ties listed."""
    a4 = load_a4() if a4 is None else a4
    grids = {int(r.a4_row): a4_grid(float(r.regular_price)) for r in a4.itertuples()}
    obs = parse.price_grid(cells_by_key)
    rows = []
    for j in sorted(obs):
        same = [r for r, g in grids.items() if tuple(sorted(g)) == tuple(sorted(obs[j]))]
        rows.append({"key": j, "equals_own_a4_grid": tuple(sorted(obs[j])) == tuple(sorted(grids.get(j, ()))),
                     "a4_rows_with_same_grid": same})
    return pd.DataFrame(rows)


def check_rendering(texts: dict[int, str], a4: pd.DataFrame, source: str) -> pd.DataFrame:
    """Internal coherence of a literal rendering (name in A4, price on that product's grid)."""
    m = A4Matcher(a4)
    rows = []
    for i, t in sorted(texts.items()):
        p = parse.parse_product_question_text(t) or {}
        hits = m.match(p.get("name", ""))
        cents = parse.amount_to_cents(p["price"]) if p.get("price") else None
        on = None
        if len(hits) == 1 and cents is not None:
            on = cents in a4_grid(float(a4.loc[a4.a4_row == hits[0], "regular_price"].iloc[0]))
        rows.append({"source": source, "k": i, "a4_rows": hits, "price_on_named_product_grid": on})
    return pd.DataFrame(rows)


def decode_codes(cells: pd.DataFrame, code_map: dict[str, float]) -> pd.Series:
    """THE single point where a clean W4 code becomes an outcome y. `cells` holds pid, item, code for the
    already-restricted (person, canonical item) scope only. Kept separate so tests can spy on its input."""
    return cells["code"].map(code_map)


def remap_answers(w4: pd.DataFrame, cells: pd.DataFrame, code_map: dict[str, float],
                  pids: set | None, items: set | None) -> pd.DataFrame:
    """Clean W4 answers at QID9_k -> canonical a4_row, ONLY for verified persons in `pids` and canonical
    items in `items` (both required; pass None only after a valid test unlock). The scope is applied to
    persons and canonical items BEFORE any code is read for decoding. Join on (pid, k); never on order.
    Returns pid, item (= a4_row), k, code, y."""
    ok = cells[cells["person_verified"]]
    if pids is not None:
        ok = ok[ok["pid"].isin(pids)]
    if items is not None:
        ok = ok[ok["a4_row"].isin(items)]
    ok = ok[["pid", "k", "a4_row"]]
    sub = w4[w4["pid"].isin(set(ok["pid"]))]
    long = parse.target_codes(sub).rename(columns={"item": "k"})
    out = long.merge(ok, on=["pid", "k"], how="inner")
    out["item"] = out["a4_row"].astype(int)
    dup = out.duplicated(["pid", "item"])
    if dup.any():
        raise ValueError("two positions map to the same canonical item for a person")
    out = out[["pid", "item", "k", "code"]].reset_index(drop=True)
    out["y"] = decode_codes(out, code_map)
    return out.sort_values(["pid", "item"]).reset_index(drop=True)
