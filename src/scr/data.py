"""Dataset access (revision-pinned) and the outcome-safe data audit.

Download path (Colab or any host that can reach huggingface.co):
    fetch_minimal(revision, out_dir) -> manifest.json with path, revision, sha256, size.
Paths are resolved by listing the repo at the pinned revision and matching basenames; nothing is
guessed. If the host cannot reach the Hub, the same audit runs on files the author uploads into
``data/raw/`` (manifest then records local checksums and 'revision: unverified').
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import parse
from .utils import LOG, atomic_write_json, sha256_file

REPO_ID = "LLM-Digital-Twin/Twin-2K-500"
PINNED_REVISION = "f883165a3026fde855dfd448e0cd16443ab257b6"   # coordinator's audit revision
REQUIRED = {
    "catalog": "question_catalog.json",
    "w13": "wave1_3_response.csv",
    "w4": "wave4_response.csv",
    "raw_w4_numbers": "raw_data/wave_4_numbers_anonymized.csv",
}
OPTIONAL = {
    "raw_w4_labels": "raw_data/wave_4_labels_anonymized.csv",
    "raw_w3_numbers": "raw_data/wave_3_numbers_anonymized.csv",
    "raw_w1_labels": "raw_data/wave_1_labels_anonymized.csv",   # independent check of QID11-24 decoding
}
# rendered per-person wave-4 question blocks (product identity source); read pid + wave4_Q_wave4_A only
CHUNK_GLOB = "wave_split/chunks/wave_persona_chunk_*.parquet"
CHUNK_COLUMNS = ["pid", "wave4_Q_wave4_A"]


# ---------------------------------------------------------------------------------------------
# Download / manifest
# ---------------------------------------------------------------------------------------------
def resolve_paths(repo_files: list[str], wanted: dict[str, str]) -> dict[str, str]:
    """Map logical names to repo paths. A wanted value containing '/' must match a path suffix;
    otherwise the basename must match exactly one file."""
    out = {}
    for k, w in wanted.items():
        if "/" in w:
            hits = [f for f in repo_files if f == w or f.endswith("/" + w)]
        else:
            hits = [f for f in repo_files if f.split("/")[-1] == w]
        if len(hits) == 1:
            out[k] = hits[0]
        elif len(hits) > 1:
            raise ValueError(f"ambiguous {w}: {hits}")
    return out


def fetch_minimal(out_dir: str | Path, revision: str = PINNED_REVISION, include_optional: bool = True,
                  token=None) -> dict:
    """token=False forces anonymous access (public files only; no stored credential is read)."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=token)
    info = api.dataset_info(REPO_ID, revision=revision)
    files = api.list_repo_files(REPO_ID, repo_type="dataset", revision=revision)
    wanted = dict(REQUIRED, **(OPTIONAL if include_optional else {}))
    paths = resolve_paths(files, wanted)
    import fnmatch
    for f in sorted(files):
        if fnmatch.fnmatch(f, CHUNK_GLOB) or fnmatch.fnmatch(f, "*/" + CHUNK_GLOB):
            paths[f"chunk:{f.split('/')[-1]}"] = f
    missing = [k for k in REQUIRED if k not in paths]
    if missing:
        raise FileNotFoundError(f"required files not found at {revision}: {missing}")
    out_dir = Path(out_dir)
    man = {"repo_id": REPO_ID, "revision": revision, "resolved_sha": getattr(info, "sha", None),
           "license": (getattr(info, "card_data", None) or {}).get("license") if getattr(info, "card_data", None) else None,
           "gated": getattr(info, "gated", None), "files": {}}
    for k, p in paths.items():
        local = hf_hub_download(REPO_ID, p, repo_type="dataset", revision=revision, local_dir=out_dir, token=token)
        man["files"][k] = {"repo_path": p, "local": str(local), "sha256": sha256_file(local),
                           "bytes": Path(local).stat().st_size}
    atomic_write_json(out_dir / "manifest.json", man)
    return man


def manifest_from_local(raw_dir: str | Path) -> dict:
    raw_dir = Path(raw_dir)
    man = {"repo_id": REPO_ID, "revision": "unverified-local-upload", "files": {}}
    for k, rel in dict(REQUIRED, **OPTIONAL).items():
        cands = [p for p in raw_dir.rglob(Path(rel).name)]
        if len(cands) == 1:
            man["files"][k] = {"repo_path": rel, "local": str(cands[0]), "sha256": sha256_file(cands[0]),
                               "bytes": cands[0].stat().st_size}
    for c in sorted(raw_dir.rglob("wave_persona_chunk_*.parquet")):
        man["files"][f"chunk:{c.name}"] = {"repo_path": f"wave_split/chunks/{c.name}", "local": str(c),
                                           "sha256": sha256_file(c), "bytes": c.stat().st_size}
    atomic_write_json(raw_dir / "manifest.json", man)
    return man


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------
@dataclass
class Bundle:
    w13: pd.DataFrame
    w4: pd.DataFrame
    catalog: list[dict]
    raw_w4: pd.DataFrame
    raw_w4_labels: pd.DataFrame | None = None
    raw_w3: pd.DataFrame | None = None
    raw_w1_labels: pd.DataFrame | None = None
    raw_w1_importids: dict | None = None
    w4_blocks: dict | None = None          # pid -> wave4_Q_wave4_A JSON (rendered questions)
    manifest: dict = field(default_factory=dict)


def load_bundle(manifest: dict) -> Bundle:
    f = manifest["files"]
    get = lambda k: f[k]["local"] if k in f else None
    return Bundle(
        w13=parse.read_clean_csv(get("w13")), w4=parse.read_clean_csv(get("w4")),
        catalog=parse.load_catalog(get("catalog")), raw_w4=parse.read_raw_qualtrics(get("raw_w4_numbers")),
        raw_w4_labels=parse.read_raw_qualtrics(get("raw_w4_labels")) if get("raw_w4_labels") else None,
        raw_w3=parse.read_raw_qualtrics(get("raw_w3_numbers")) if get("raw_w3_numbers") else None,
        raw_w1_labels=parse.read_raw_qualtrics(get("raw_w1_labels")) if get("raw_w1_labels") else None,
        raw_w1_importids=parse.raw_importids(get("raw_w1_labels")) if get("raw_w1_labels") else None,
        w4_blocks=load_w4_blocks([v["local"] for k, v in f.items() if k.startswith("chunk:")]),
        manifest=manifest)


def load_w4_blocks(paths: list[str]) -> dict | None:
    """Read ONLY pid + wave4_Q_wave4_A from the wave_split chunks; duplicate pids are an error."""
    if not paths:
        return None
    import pyarrow.parquet as pq
    out: dict[str, str] = {}
    for p in sorted(paths):
        t = pq.read_table(p, columns=CHUNK_COLUMNS).to_pydict()
        for pid, blk in zip(t["pid"], t["wave4_Q_wave4_A"]):
            pid = str(pid).strip()
            if pid in out:
                raise ValueError(f"pid {pid} appears in more than one chunk")
            out[pid] = blk
    return out


# ---------------------------------------------------------------------------------------------
# Audit helpers (outcome-free unless stated)
# ---------------------------------------------------------------------------------------------
def aligned_agreement(a: pd.DataFrame, a_cols: list[str], b: pd.DataFrame, b_cols: list[str]) -> dict:
    """Structural equality of two pid-aligned code tables, column a_cols[i] vs b_cols[i]. Counts only.

    Two metrics with distinct names (never conflated):
    * agree_text: exact equality of the stripped export strings (e.g. "1" vs "1.0" counts as different);
    * agree_numeric: equality of numeric values, compared only where BOTH cells are non-empty and parse as
      integer-valued numbers. Cells that are empty, non-numeric, or numeric but not integer-valued
      (ambiguous as a code) are counted and excluded, never coerced."""
    A = a.set_index("pid")[a_cols]
    B = b.set_index("pid")[b_cols]
    common = A.index.intersection(B.index)
    A = np.char.strip(A.loc[common].to_numpy(dtype=str))
    B = np.char.strip(B.loc[common].to_numpy(dtype=str))
    miss = lambda X: np.isin(X, ["", "nan", "None", "NaN"])
    mA, mB = miss(A), miss(B)
    def num(X, m):
        v = pd.to_numeric(pd.Series(X.ravel()), errors="coerce").to_numpy().reshape(X.shape)
        nonnum = ~m & np.isnan(v)
        nonint = ~m & ~nonnum & (v != np.round(v))
        return v, nonnum, nonint
    vA, nnA, niA = num(A, mA)
    vB, nnB, niB = num(B, mB)
    usable = ~mA & ~mB & ~nnA & ~nnB & ~niA & ~niB
    both = ~mA & ~mB
    return {"pids": int(len(common)), "cells": int(A.size), "both_nonmissing": int(both.sum()),
            "missing_either": int((mA | mB).sum()), "non_numeric_either": int((nnA | nnB).sum()),
            "non_integer_either": int((niA | niB).sum()),
            "agree_text": int((A == B).sum()), "agree_text_nonmissing": int(((A == B) & both).sum()),
            "numeric_compared": int(usable.sum()), "agree_numeric": int((usable & (vA == vB)).sum())}


def doc_price_identity_test(products_doc: pd.DataFrame, grid: dict[int, tuple[int, ...]]) -> dict:
    """Structural identity test: is the instrument-doc example price for QID9_i a level of index i's
    grid, and of how many other indices' grids? Example prices are NEVER used as model inputs."""
    rows = []
    for _, r in products_doc.iterrows():
        c = parse.amount_to_cents(str(r["doc_example_price"]))
        i = int(r["doc_index"])
        in_own = c in grid.get(i, ())
        in_other = sum(1 for j, g in grid.items() if j != i and c in g)
        rows.append({"index": i, "doc_cents": c, "in_own_grid": in_own, "n_other_grids_containing": in_other})
    d = pd.DataFrame(rows)
    nz = d[d["doc_cents"] != 0]
    return {"n_items": int(len(d)), "in_own_grid": int(d["in_own_grid"].sum()),
            "nonzero_items": int(len(nz)), "nonzero_in_own_grid": int(nz["in_own_grid"].sum()),
            "nonzero_unique_to_own_grid": int((nz["in_own_grid"] & (nz["n_other_grids_containing"] == 0)).sum()),
            "detail": d.to_dict("records")}


def catalog_piping(catalog: list[dict]) -> pd.DataFrame:
    rows = []
    for d in catalog:
        qid = d.get("QuestionID") or d.get("catalog_csv_column")
        if not (isinstance(qid, str) and qid.startswith("QID9_")):
            continue
        text = str(d.get("QuestionText", ""))
        rows.append({"QuestionID": qid, "wave": d.get("wave") or d.get("Wave"),
                     "formatted_column": d.get("formatted_column"), "catalog_csv_column": d.get("catalog_csv_column"),
                     "piped_fields": ";".join(parse.piped_fields(text)),
                     "parsed": bool(parse.parse_product_question_text(text))})
    return pd.DataFrame(rows)


def run_structural_audit(b: Bundle, products_doc: pd.DataFrame | None = None) -> dict:
    """Outcome-free audit. Returns a JSON-serialisable dict; no Yes/No rates are computed."""
    rep: dict = {"manifest": {k: {kk: v[kk] for kk in ("repo_path", "sha256", "bytes")}
                              for k, v in b.manifest.get("files", {}).items()},
                 "revision": b.manifest.get("revision")}
    rep["shapes"] = {"w13": list(b.w13.shape), "w4": list(b.w4.shape), "raw_w4": list(b.raw_w4.shape)}
    rep["pid"] = {k: {"n": int(df["pid"].nunique()), "dup": int(df["pid"].duplicated().sum())}
                  for k, df in {"w13": b.w13, "w4": b.w4, "raw_w4": b.raw_w4}.items()}
    rep["pid"]["same_set_w13_w4"] = set(b.w13["pid"]) == set(b.w4["pid"])
    rep["pid"]["same_set_w4_raw"] = set(b.w4["pid"]) == set(b.raw_w4["pid"])
    rep["qid9_present"] = {k: int(sum(c in df.columns for c in parse.TARGET_COLS)) for k, df in
                           {"w13": b.w13, "w4": b.w4}.items()}
    rep["catalog"] = {"type": type(b.catalog).__name__, "n": len(b.catalog),
                      "keys": sorted({k for d in b.catalog for k in d})}
    pip = catalog_piping(b.catalog)
    rep["catalog_qid9"] = {"n_entries": int(len(pip)),
                           "with_piped_fields": int((pip["piped_fields"] != "").sum()) if len(pip) else 0,
                           "with_parsable_product_text": int(pip["parsed"].sum()) if len(pip) else 0,
                           "examples": pip.head(3).to_dict("records")}
    # No outcome-code frequency counts here (pre-unlock path): only structural equality checks below.
    rep["raw_w4_vs_clean_w4"] = aligned_agreement(b.raw_w4, parse.RAW_W4_COLS, b.w4, parse.TARGET_COLS)
    rep["w13_vs_w4_qid9"] = aligned_agreement(b.w13, parse.TARGET_COLS, b.w4, parse.TARGET_COLS)
    if b.raw_w3 is not None:
        # exact raw W3 export names are "{i}_choice questions" (space + literal word); never skipped silently
        ch = [f"{i}_choice questions" for i in range(1, 41)]
        present = [c for c in ch if c in b.raw_w3.columns]
        rep["raw_w3_choice_columns"] = {"pattern": "{i}_choice questions", "present": len(present), "expected": 40}
        if len(present) == 40:
            rep["raw_w3_choice_vs_clean_w13"] = aligned_agreement(b.raw_w3, ch, b.w13, parse.TARGET_COLS)
    # price strings
    prices = {}
    cells = {}
    for src, df, col in (("w4_test", b.raw_w4, "randDollarsString_test"), ("w4", b.raw_w4, "randDollarsString"),
                         ("w3", b.raw_w3, "randDollarsString")):
        if df is None or col not in df.columns:
            continue
        c, rf = parse.price_cells(df, col)
        cells[src] = c
        g = parse.price_grid(c)
        prices[src] = {"cells": int(len(c)), "ok": int((c["status"] == "ok").sum()),
                       "missing": int((c["status"] == "missing").sum()),
                       "conflict": int((c["status"] == "conflict").sum()),
                       # distinct metrics: every key 1..40 present (repeats allowed) vs
                       # every key exactly once; their difference = complete rows with repeated keys
                       "rows_all_keys_present": int(rf["all_keys_present"].sum()),
                       "rows_each_key_exactly_once": int(rf["each_key_exactly_once"].sum()),
                       "rows_all_keys_present_with_repeats": int((rf["all_keys_present"] & ~rf["each_key_exactly_once"]).sum()),
                       "rows_with_missing": int(rf["has_missing"].sum()),
                       "rows_with_conflict": int(rf["has_conflict"].sum()),
                       "rows_out_of_range_idx": int((rf["out_of_range_idx"] > 0).sum()),
                       "levels_per_index": sorted({len(v) for v in g.values()}),
                       "all_grids_include_zero": all(0 in v for v in g.values()),
                       "n_indices_with_grid": len(g)}
        prices[src]["_grid"] = {str(k): list(v) for k, v in g.items()}
    if "w3" in cells and "w4" in cells:
        a = b.raw_w3.set_index("pid")["randDollarsString"]
        bb = b.raw_w4.set_index("pid")["randDollarsString"]
        common = a.index.intersection(bb.index)
        prices["w3_equals_w4_string_pids"] = int((a.loc[common] == bb.loc[common]).sum())
    if "w3" in prices and "w4_test" in prices:
        prices["same_grid_w3_vs_w4_test"] = prices["w3"]["_grid"] == prices["w4_test"]["_grid"]
    if "w4_test" in cells and "w3" in cells:
        m = cells["w4_test"].merge(cells["w3"], on=["pid", "index"], suffixes=("_t", "_3"))
        both = m[(m["status_t"] == "ok") & (m["status_3"] == "ok")]
        prices["w4_test_vs_w3_cell_equal"] = {"both_ok": int(len(both)),
                                              "equal": int((both["cents_t"] == both["cents_3"]).sum())}
        # assignment frequencies per index (outcome-free), to check uniform randomisation
        freq = cells["w4_test"][cells["w4_test"]["status"] == "ok"].groupby(["index", "cents"]).size()
        prices["w4_test_level_count_range"] = [int(freq.min()), int(freq.max())]
    rep["prices"] = prices
    if b.w4_blocks is not None:
        rep["identity"] = identity_audit(b)
    if products_doc is not None and "w4_test" in prices:
        g = {int(k): tuple(v) for k, v in prices["w4_test"]["_grid"].items()}
        rep["doc_price_identity_w4_test"] = doc_price_identity_test(products_doc, g)
    return rep


def identity_audit(b: Bundle) -> dict:
    """Outcome-free: rendered-text canonical mapping, per-person permutation checks, token-order
    cross-check, key-grid check. Never reads Answers."""
    from . import identity as I
    a4 = I.load_a4()
    cells, persons = I.build_canonical_map(b.w4_blocks, a4)
    out = {"persons": int(len(persons)), "persons_verified": int(persons["verified"].sum()),
           "persons_40_questions": int((persons["n_questions"] == 40).sum()),
           "cells": int(len(cells)), "cells_ok": int((cells["status"] == "ok").sum()),
           "cells_unmatched": int((cells["status"] == "no_match").sum()),
           "cells_ambiguous": int((cells["status"] == "ambiguous").sum()),
           "k_equals_a4_index": int((cells["a4_row"] == cells["k"]).sum())}
    for src, df, col in (("w4_test", b.raw_w4, "randDollarsString_test"), ("w3", b.raw_w3, "randDollarsString")):
        if df is not None and col in df.columns:
            out[f"token_crosscheck_{src}"] = I.crosscheck_tokens(cells, I.token_order(df, col))
            kg = I.key_grid_check(parse.price_cells(df, col)[0], a4)
            out[f"key_grid_{src}"] = {"keys": int(len(kg)), "all_equal_own_a4_grid": bool(kg["equals_own_a4_grid"].all()),
                                      "keys_sharing_grid": int((kg["a4_rows_with_same_grid"].map(len) > 1).sum())}
    return out


# ---------------------------------------------------------------------------------------------
# External aggregate notes (coordinator, Colab CPU, revision f883165a...) as executable checks
# ---------------------------------------------------------------------------------------------
EXTERNAL_EXPECTED = {
    "shapes.w13": [2058, 761], "shapes.w4": [2058, 127],
    "pid.w13.n": 2058, "pid.w4.n": 2058, "pid.same_set_w13_w4": True,
    "qid9_present.w13": 40, "qid9_present.w4": 40,
    "catalog.type": "list",
    "raw_w4_vs_clean_w4.agree_text": 82320, "raw_w4_vs_clean_w4.cells": 82320,
    "w13_vs_w4_qid9.agree_text": 69059,
    # W3 '{i}_choice questions' vs W1-3 QID9_i, ID-aligned (separate Colab diagnostic, pd.to_numeric): numeric
    # equivalence 46632/82320, exact export string 42000, zero missing. W3 answers stay EXCLUDED from features.
    "raw_w3_choice_vs_clean_w13.agree_numeric": 46632, "raw_w3_choice_vs_clean_w13.agree_text": 42000,
    "raw_w3_choice_vs_clean_w13.cells": 82320, "raw_w3_choice_vs_clean_w13.missing_either": 0,
    "raw_w3_choice_columns.present": 40,
    "prices.w3_equals_w4_string_pids": 2058,
    # W4 _test price string (separate diagnostic): all 40 keys present 1989; each key exactly once 1946;
    # complete rows with repeated keys 43. Distinct names; the 1946 also equals the token-crosscheck persons.
    "prices.w4_test.rows_all_keys_present": 1989, "prices.w4_test.rows_each_key_exactly_once": 1946,
    "prices.w4_test.rows_all_keys_present_with_repeats": 43,
    "prices.w4_test.rows_with_missing": 69,
    "prices.w4_test.rows_with_conflict": 62,
    "prices.w4_test.ok": 82177, "prices.w4_test.cells": 82320,
    "prices.w3.ok": 82243,
    "prices.w4_test.levels_per_index": [11], "prices.w3.levels_per_index": [11],
    "prices.w4_test.all_grids_include_zero": True, "prices.w3.all_grids_include_zero": True,
    "prices.same_grid_w3_vs_w4_test": True,
    # product identity counts (external CPU Colab audit, wave_split chunks, pid + wave4_Q_wave4_A only)
    "identity.persons": 2058, "identity.persons_40_questions": 2058, "identity.persons_verified": 2058,
    "identity.cells": 82320, "identity.cells_ok": 82320, "identity.cells_unmatched": 0,
    "identity.k_equals_a4_index": 2027,
    "identity.token_crosscheck_w4_test.persons": 1946, "identity.token_crosscheck_w4_test.cells": 77840,
    "identity.token_crosscheck_w4_test.key_equals_rendered_item": 77840,
    "identity.token_crosscheck_w4_test.price_equals_rendered_price": 77831,
    "identity.token_crosscheck_w3.persons": 1979, "identity.token_crosscheck_w3.cells": 79160,
    "identity.token_crosscheck_w3.key_equals_rendered_item": 79160,
    "identity.token_crosscheck_w3.price_equals_rendered_price": 79160,
    "identity.key_grid_w4_test.all_equal_own_a4_grid": True, "identity.key_grid_w4_test.keys_sharing_grid": 6,
}


# Separate Colab CPU audit (notebook Twin2K_Colab_CPU_Audit.ipynb cells 13-15, 18 Dec 2026,
# revision f883165a, salt twin2k500-scr-v1). Comparison targets ONLY: they never open the gate or count as a run
# of this pipeline. Applicable only to this revision + config.
EXTERNAL_PREPARE_CONTEXT = {"revision": PINNED_REVISION, "split_salt": "twin2k500-scr-v1",
                            "split_fractions": {"dev_frame": 0.15, "dev_truth": 0.2, "test_frame": 0.25, "test_truth": 0.4},
                            "n_dev_products": 10, "n_test_products": 10, "min_valid_per_role": 50}
EXTERNAL_PREPARE_EXPECTED = {
    "lock.role_sizes": [297, 382, 501, 878],
    "lock.n_eligible_items": 40,
    "lock.dev_products": [3, 6, 11, 15, 16, 17, 20, 21, 26, 35],
    "decoding.n_fields_ok": 14,
    "decoding.values_compared": 28812,          # 14 x 2058, 0 missing, 0 mismatch
    "decoding.mismatches": 0,
    "linkage.n_expected": 6790,
    "linkage.compared": 6790,
    "linkage.both_missing": 0, "linkage.label_only": 0, "linkage.code_only": 0, "linkage.label_unmapped": 0,
    "linkage.cells_with_unmapped_code": 0,
    "linkage.code_map": {"1": 1.0, "2": 0.0},
    "linkage.class_counts_label": {"yes": 2894, "no": 3896},
    "linkage.disagreements": 0,
}


def external_prepare_observed(status: dict, lock: dict | None) -> dict:
    lk = lock or {}
    dec = (status.get("profile_decoding") or {}).get("fields", {})
    li = status.get("linkage_dev") or {}
    from .splits import ROLES
    return {
        "lock.role_sizes": [lk.get("role_sizes", {}).get(r) for r in ROLES] if lk else None,
        "lock.n_eligible_items": len(lk.get("meta", {}).get("eligible_items", [])) if lk else None,
        "lock.dev_products": lk.get("products", {}).get("dev_products") if lk else None,
        "decoding.n_fields_ok": (status.get("profile_decoding") or {}).get("n_fields_ok"),
        "decoding.values_compared": sum(f.get("n_compared", 0) for f in dec.values()) if dec else None,
        "decoding.mismatches": sum(f.get("n_compared", 0) - f.get("n_agree", 0) for f in dec.values()) if dec else None,
        **{f"linkage.{k}": li.get(k) for k in ("n_expected", "compared", "both_missing", "label_only", "code_only",
                                              "label_unmapped", "cells_with_unmapped_code", "code_map", "class_counts_label")},
        "linkage.disagreements": (li.get("disagree_label_yes_code_no", 0) + li.get("disagree_label_no_code_yes", 0)) if li else None,
    }


def check_external_prepare(status: dict, lock: dict | None, cfg: dict, revision: str | None) -> pd.DataFrame:
    """Compare this pipeline's prepare outputs with the external audit. Report-only (never gates)."""
    ctxt = {"revision": revision, **{k: cfg.get(k) for k in EXTERNAL_PREPARE_CONTEXT if k != "revision"}}
    applicable = ctxt == EXTERNAL_PREPARE_CONTEXT
    obs = external_prepare_observed(status, lock)
    rows = [{"check": k, "expected": json.dumps(v), "observed": json.dumps(obs.get(k), default=str),
             "applicable": applicable, "pass": bool(applicable and obs.get(k) == v)} for k, v in EXTERNAL_PREPARE_EXPECTED.items()]
    return pd.DataFrame(rows)


def _get(d: dict, dotted: str):
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return "<absent>"
        cur = cur[part]
    return cur


def check_external(rep: dict, expected: dict = EXTERNAL_EXPECTED) -> pd.DataFrame:
    rows = [{"check": k, "expected": v, "observed": _get(rep, k), "pass": _get(rep, k) == v}
            for k, v in expected.items()]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Displayed-price attribution test (DEV roles x non-test products only; uses dev outcomes)
# ---------------------------------------------------------------------------------------------
def _logit_fe(y: np.ndarray, item: np.ndarray, x: np.ndarray, iters: int = 50) -> tuple[float, float, float]:
    """Logistic regression with item fixed effects + common slope on x. Returns (beta, se, loglik)."""
    items, inv = np.unique(item, return_inverse=True)
    J = len(items)
    X = np.zeros((len(y), J + 1))
    X[np.arange(len(y)), inv] = 1
    X[:, J] = x
    w = np.zeros(J + 1)
    for _ in range(iters):
        eta = X @ w
        p = 1 / (1 + np.exp(-eta))
        g = X.T @ (y - p)
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-8 * np.eye(J + 1)
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-9:
            break
    p = np.clip(1 / (1 + np.exp(-(X @ w))), 1e-12, 1 - 1e-12)
    ll = float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
    cov = np.linalg.inv(H)
    return float(w[J]), float(np.sqrt(cov[J, J])), ll


def price_attribution_test(y_long: pd.DataFrame, cells_by_src: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """For each candidate price source: regress W4 purchase on the within-index price-level rank
    (0..10 scaled to [0,1]) with item fixed effects, on cells where every candidate is 'ok'.

    DEV-ONLY DIAGNOSTIC: it cannot identify the shown price and can never enable E2.
    'diagnostic_favoured' marks z < -3 and a >= 10 log-lik lead; it is descriptive only.
    NOTE: rows must already be keyed by canonical item and the price key aligned to it.
    """
    base = y_long.dropna(subset=["y"])[["pid", "item", "y"]].rename(columns={"item": "index"})
    for src, c in cells_by_src.items():
        ok = c[c["status"] == "ok"][["pid", "index", "cents"]].rename(columns={"cents": f"c_{src}"})
        base = base.merge(ok, on=["pid", "index"], how="inner")
    rows = []
    for src in cells_by_src:
        col = f"c_{src}"
        rank = base.groupby("index")[col].rank(method="dense") - 1
        x = (rank / rank.groupby(base["index"]).transform("max").replace(0, 1)).to_numpy(float)
        beta, se, ll = _logit_fe(base["y"].to_numpy(float), base["index"].to_numpy(), x)
        rows.append({"source": src, "n_cells": int(len(base)), "beta": beta, "se": se, "z": beta / se, "loglik": ll})
    out = pd.DataFrame(rows)
    best = out["loglik"].max()
    out["ll_gap_to_best"] = best - out["loglik"]
    out["diagnostic_favoured"] = (out["z"] < -3) & (out["ll_gap_to_best"] == 0) & \
                       (out["loglik"] - out["loglik"].where(out["loglik"] != best).max() >= 10)
    return out
