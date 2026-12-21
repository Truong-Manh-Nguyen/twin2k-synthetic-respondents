"""Parsers for the Twin-2K-500 files (revision-pinned; see configs/experiment_v1.yaml).

Rules (brief + coordinator's external schema audit, 17 Dec 2026):
* Join only on (pid, column name) or (pid, index). Never on row order or column order.
* Target = wave-4 purchase items QID9_1..QID9_40 in the clean ``wave4_response.csv``
  (raw equivalent ``{i}_Q295`` in ``raw_data/wave_4_numbers_anonymized.csv``).
* Wave 3 ALSO contains the 40 purchase items (repeated measure): every W1-3 QID9_* field and every
  price string is excluded from features (see scr.profiles).
* Price strings are candidates only. ``randDollarsString`` is identical in W3 and W4 (external
  audit), so it is NOT evidence of the W4 displayed price. ``randDollarsString_test`` is
  ``index:$amount`` tokens separated by ';' with a junk prefix. Tokens carry an explicit index:
  we never assign indices by token order and never resolve duplicates with a dict overwrite.
  A (pid, index) cell is *unambiguous* iff it has >=1 token and exactly one distinct amount after
  rounding to integer cents; otherwise it is 'missing' or 'conflict'.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

PID_CANDIDATES = ("pid", "TWIN_ID", "PID", "twin_id")
N_ITEMS = 40
TARGET_COLS = [f"QID9_{i}" for i in range(1, N_ITEMS + 1)]
RAW_W4_COLS = [f"{i}_Q295" for i in range(1, N_ITEMS + 1)]
PRICE_STRING_COLS = ("randDollarsString_test", "randDollarsString", "randDollarString")
YES_TEXT = "yes, i would purchase the product"
NO_TEXT = "no, i would not purchase the product"
TOKEN_RE = re.compile(r"(\d+)\s*:\s*(\$?\s*[\d.,]+|free|\$0 \(product is free\))", re.I)


def find_pid_col(columns: Iterable[str]) -> str:
    cols = list(columns)
    for c in PID_CANDIDATES:
        if c in cols:
            return c
    raise KeyError(f"No pid column among {PID_CANDIDATES}; first columns: {cols[:10]}")


# ---------------------------------------------------------------------------------------------
# CSV readers
# ---------------------------------------------------------------------------------------------
def read_clean_csv(path: str) -> pd.DataFrame:
    """Clean response CSV (one header row, one row per pid). All values kept as str."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    pc = find_pid_col(df.columns)
    df[pc] = df[pc].astype(str).str.strip()
    if pc != "pid":
        df = df.rename(columns={pc: "pid"})
    return df


def read_raw_qualtrics(path: str, skiprows: list[int] | None = None) -> pd.DataFrame:
    """Raw Qualtrics export. Coordinator's audit: read dtype=str with skiprows=[1, 2].

    After skipping, any remaining row whose TWIN_ID is not all digits is dropped and counted in
    ``df.attrs['n_nonnumeric_id_rows']`` so that a different header layout is visible, not silent.
    """
    skiprows = [1, 2] if skiprows is None else skiprows
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, low_memory=False,
                     skiprows=skiprows)
    df.columns = [c.strip() for c in df.columns]
    pc = find_pid_col(df.columns)
    ids = df[pc].astype(str).str.strip()
    ok = ids.str.fullmatch(r"\d+")
    out = df[ok].copy()
    out[pc] = ids[ok]
    out = out.rename(columns={pc: "pid"}) if pc != "pid" else out
    out.attrs["n_nonnumeric_id_rows"] = int((~ok).sum())
    return out.reset_index(drop=True)


def raw_importids(path: str) -> dict[str, str]:
    """Column -> Qualtrics ImportId from the 3rd header row ({"ImportId":"QID11"}), read alone.
    Lets raw columns be matched to catalogue QuestionIDs without trusting export tags."""
    hdr = pd.read_csv(path, dtype=str, keep_default_na=False, nrows=2, header=0)
    hdr.columns = [c.strip() for c in hdr.columns]
    out = {}
    for c in hdr.columns:
        try:
            out[c] = str(json.loads(hdr[c].iloc[1]).get("ImportId", ""))
        except (ValueError, AttributeError):
            out[c] = ""
    return out


def code_purchase_label(v: Any) -> float:
    if not isinstance(v, str):
        return np.nan
    s = re.sub(r"\s+", " ", v).strip().lower()
    return 1.0 if s == YES_TEXT else 0.0 if s == NO_TEXT else np.nan


# ---------------------------------------------------------------------------------------------
# Price strings
# ---------------------------------------------------------------------------------------------
def amount_to_cents(s: str) -> int | None:
    low = s.strip().lower()
    if low == "free" or "product is free" in low:
        return 0
    clean = re.sub(r"[^\d.]", "", low)
    if not clean or clean == "." or clean.count(".") > 1:
        return None
    return int(round(float(clean) * 100))


def parse_price_tokens(s: str) -> tuple[list[tuple[int, int, int | None]], int]:
    """Return ([(order, index, cents)], n_unparsed_fragments) for one price string.

    Only fragments that look like ``index:amount`` count; junk prefixes are ignored and counted.
    """
    if not isinstance(s, str) or not s.strip():
        return [], 0
    toks, bad = [], 0
    for order, frag in enumerate(s.split(";")):
        frag = frag.strip()
        if not frag:
            continue
        m = TOKEN_RE.search(frag)
        if not m:
            bad += 1
            continue
        toks.append((order, int(m.group(1)), amount_to_cents(m.group(2))))
    return toks, bad


def price_cells(df: pd.DataFrame, col: str, n_items: int = N_ITEMS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per (pid, index in 1..n_items): status in {ok, missing, conflict}, cents if ok.

    Returns (cells, row_flags). row_flags per pid: all_keys_present (each index has >= 1 usable token;
    identical repeats allowed), each_key_exactly_once (= legacy complete_distinct), any missing index,
    any conflicting duplicated price, out-of-range indices.
    """
    recs, row_flags = [], []
    for pid, s in zip(df["pid"], df[col]):
        toks, _bad = parse_price_tokens(s)
        by_idx: dict[int, list[int | None]] = {}
        for _o, idx, c in toks:
            by_idx.setdefault(idx, []).append(c)
        missing = conflict = 0
        for i in range(1, n_items + 1):
            vals = by_idx.get(i, [])
            distinct = {v for v in vals if v is not None}
            if not vals or not distinct:
                status, cents = "missing", None
                missing += 1
            elif len(distinct) > 1:
                status, cents = "conflict", None
                conflict += 1
            else:
                status, cents = "ok", next(iter(distinct))
            recs.append({"pid": pid, "index": i, "status": status, "cents": cents,
                         "n_tokens": len(vals)})
        out_of_range = sum(1 for k in by_idx if not 1 <= k <= n_items)
        all_present = missing == 0                       # every key has >= 1 token with a usable price
        exactly_once = all_present and all(len(by_idx.get(i, [])) == 1 for i in range(1, n_items + 1))
        row_flags.append({"pid": pid, "all_keys_present": all_present, "each_key_exactly_once": exactly_once,
                          "complete_distinct": exactly_once, "has_missing": missing > 0,
                          "has_conflict": conflict > 0, "out_of_range_idx": out_of_range})
    return pd.DataFrame(recs), pd.DataFrame(row_flags)


def price_grid(cells: pd.DataFrame) -> dict[int, tuple[int, ...]]:
    ok = cells[cells["status"] == "ok"]
    return {int(i): tuple(sorted(int(v) for v in g["cents"].unique())) for i, g in ok.groupby("index")}


# ---------------------------------------------------------------------------------------------
# Target coding
# ---------------------------------------------------------------------------------------------
def infer_code_map(clean_codes: pd.Series, raw_labels: pd.Series) -> dict[str, float]:
    """Infer which clean code means Yes/No by ID-aligned comparison with raw label text.

    Both series must share the same (pid, item) MultiIndex. Returns {code: 1.0/0.0}. Raises if a
    code maps to both Yes and No in more than 1% of its aligned cells.
    """
    j = pd.DataFrame({"code": clean_codes, "lab": raw_labels.map(code_purchase_label)}).dropna()
    j = j[j["code"].astype(str).str.strip() != ""]
    out = {}
    for code, g in j.groupby("code"):
        share_yes = g["lab"].mean()
        if share_yes > 0.99:
            out[str(code)] = 1.0
        elif share_yes < 0.01:
            out[str(code)] = 0.0
        else:
            raise ValueError(f"code {code!r} is not consistently Yes or No (share yes={share_yes:.3f})")
    return out


def target_codes(w4: pd.DataFrame) -> pd.DataFrame:
    """Long table (pid, item = display position k, code) of RAW CODE STRINGS from the clean wave-4 CSV.
    No code is mapped to an outcome here. Used for structural validity counts (non-empty) only."""
    cols = [c for c in TARGET_COLS if c in w4.columns]
    if len(cols) != N_ITEMS:
        raise KeyError(f"expected {N_ITEMS} QID9_* columns, found {len(cols)}")
    m = w4[["pid"] + cols].melt(id_vars="pid", var_name="col", value_name="code")
    m["item"] = m["col"].str.extract(r"QID9_(\d+)$")[0].astype(int)
    m["code"] = m["code"].astype(str).str.strip()      # unchanged from v1.3 (validity counts, lock unchanged)
    return m[["pid", "item", "code"]].sort_values(["pid", "item"]).reset_index(drop=True)


def target_long(w4: pd.DataFrame, code_map: dict[str, float]) -> pd.DataFrame:
    """Position-keyed (pid, item = k, code, y) for tests/tools only. NOT used by `prepare`: there, codes are
    decoded only by `identity.remap_answers` after restricting persons AND canonical items."""
    m = target_codes(w4)
    m["y"] = m["code"].map(code_map)
    return m


# ---------------------------------------------------------------------------------------------
# Catalogue (list of dicts) and persona JSON
# ---------------------------------------------------------------------------------------------
def load_catalog(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        cat = json.load(f)
    if isinstance(cat, dict):  # tolerate {"questions": [...]} but record it
        cat = next((v for v in cat.values() if isinstance(v, list)), [])
    if not isinstance(cat, list) or not all(isinstance(x, dict) for x in cat):
        raise TypeError("question catalogue is expected to be a list of dicts")
    return cat


def catalog_index(cat: list[dict]) -> pd.DataFrame:
    keys = sorted({k for d in cat for k in d.keys()})
    return pd.DataFrame([{k: (json.dumps(d.get(k)) if isinstance(d.get(k), (list, dict)) else d.get(k))
                          for k in keys} for d in cat])


def iter_questions(blocks: Any) -> Iterable[dict]:
    if isinstance(blocks, str):
        blocks = json.loads(blocks)
    stack = list(blocks) if isinstance(blocks, list) else [blocks]
    while stack:
        el = stack.pop(0)
        if not isinstance(el, dict):
            continue
        if "Questions" in el:
            qs = el["Questions"]
            for q in (qs.values() if isinstance(qs, dict) else qs):
                if isinstance(q, dict):
                    yield q
        if "Elements" in el:
            stack[0:0] = list(el["Elements"])
        if "Questions" not in el and "Elements" not in el and "QuestionID" in el:
            yield el


PRODUCT_TEXT_RE = re.compile(
    r"category:\s*(?P<category>.*?)\.\s*Suppose.*?following product in that category:\s*(?P<name>.*?)\."
    r"\s*The product is priced at:\s*(?P<price>.*?)\.\s*Would you", re.S)


def parse_product_question_text(text: str) -> dict | None:
    m = PRODUCT_TEXT_RE.search(re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", text or "")))
    return None if not m else {k: v.strip() for k, v in m.groupdict().items()}


PIPED_RE = re.compile(r"\$\{[a-z]+://[^}]+\}")


def piped_fields(text: str) -> list[str]:
    """Qualtrics piped-text placeholders (e.g. ${lm://Field/2}, ${e://Field/x}) in question text."""
    return PIPED_RE.findall(text or "")
