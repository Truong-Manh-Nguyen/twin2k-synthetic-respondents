"""Build the experiment context from a loaded Bundle (protocol v1.3; lock schema ``v3-canonical-a4``).

Order:
 1. Canonical map (pid, QID9_k) -> Table A4 row from rendered product text only (outcome-free).
 2. pid split; product eligibility/split by CANONICAL item using validity counts (non-empty codes at verified
    cells; raw code strings, never mapped to y) only; joint complete-case check; lock ``v3-canonical-a4`` with a
    canonical-payload hash recomputed and checked against data/config on every load, never rewritten.
    Pre-canonical DRAFT locks are renamed ``*.obsolete`` without being opened; an older CANONICAL schema stops
    the run (LegacyLockError) and is left untouched for the author.
 3. Answer linkage verified on DEV pids x DEV canonical items only (rendered-block SelectedText vs clean W4
    code at QID9_k). If not verified -> gate closed and product-specific runs refuse. If verified, codes are
    mapped to y ONLY for dev pids x dev canonical items (scope applied before decoding, at
    ``identity.decode_codes``); test and reserve products are never decoded before a valid unlock.
 4. Price design = Table A4 grid (0-200% step 20%), uniform (labelled assumption A1). Pre-specified,
    outcome-free sensitivity: dev-pid frequencies per (pid, key) of both candidate fields (PROTOCOL §2).
    Rendered prices are never used.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import identity as I
from . import parse
from .data import Bundle
from .guard import OutcomeGuard, freeze_problems
from .pipeline import Context
from .profiles import DEFAULT_ALLOWLIST, build_profiles, check_allowlist, codes_complete_mask
from .splits import LOCK_SCHEMA, ROLES, assign_roles, choose_products, make_lock, verify_lock, write_lock
from .utils import LOG, read_json, stable_hash

DOC_PRODUCTS = Path(__file__).resolve().parents[2] / "configs" / "products_from_instrument_docs.csv"


class LegacyLockError(RuntimeError):
    pass


def data_sha256(b: Bundle) -> str:
    """Fingerprint of the split-defining inputs (catalogue, W1-3, W4, rendered chunks) + revision."""
    f = b.manifest.get("files", {})
    keys = sorted(k for k in f if k in ("catalog", "w13", "w4") or k.startswith("chunk:"))
    return stable_hash(b.manifest.get("revision"), {k: f[k].get("sha256") for k in keys})


def invalidate_obsolete_lock(lock_path: Path) -> str | None:
    """Pre-canonical DRAFT locks (no 'canonical' schema tag in the first 4 KB) were built on the refuted
    index = product reading: rename them *.obsolete-*.json without reading their pid lists.
    A canonical lock of another schema version is NOT renamed (it may be the author's real lock):
    LegacyLockError, leaving the file untouched for the author to decide."""
    if not lock_path.exists():
        return None
    with open(lock_path, encoding="utf-8") as f:
        head = f.read(4096)
    if f'"schema": "{LOCK_SCHEMA}"' in head:
        return None
    if "canonical" in head:
        raise LegacyLockError(f"{lock_path} has an older canonical schema; not modified. Author decision needed "
                              "(retire it by hand, or keep it and pin the matching code version).")
    dst = lock_path.with_name(lock_path.stem + f".obsolete-{os.urandom(3).hex()}.json")
    os.replace(lock_path, dst)
    return str(dst)


def block_answers(blocks_json, wanted_k: set[int]) -> dict[int, str]:
    """SelectedText of QID9_k (used ONLY for dev linkage verification)."""
    out = {}
    for q in parse.iter_questions(blocks_json):
        m = I.QID9_RE.match(str(q.get("QuestionID", "")))
        if m and int(m.group(1)) in wanted_k:
            t = (q.get("Answers") or {}).get("SelectedText")
            out[int(m.group(1))] = t if isinstance(t, str) else ("" if t in (None, []) else str(t))
    return out


LINKAGE_DEFAULTS = {"min_cells": 200, "min_per_class": 20, "min_coverage": 0.95, "max_disagreement_rate": 0.001}


def verify_linkage_dev(b: Bundle, cells: pd.DataFrame, dev_pids: set[str], dev_items: set[int],
                       thresholds: dict | None = None) -> dict:
    """Answer linkage on DEV pids x DEV canonical items only (independent of product identity and price).

    Per expected cell (verified person x dev item): label = rendered-block SelectedText at QID9_k,
    code = clean W4 code at QID9_k. Categories, all counted:
      both_missing (true item non-response, allowed) | label_only / code_only (one-sided, error) |
      label_unmapped (text that is neither Yes nor No, error) | compared.
    The code map is inferred on compared cells; it must have exactly two codes, one per class, each code
    >= 99% one label, each class >= min_per_class cells. Codes outside the map are errors. Refuses
    (verified=False, with reasons) when evidence is insufficient: compared < min_cells or
    (compared + both_missing) / n_expected < min_coverage."""
    th = dict(LINKAGE_DEFAULTS, **(thresholds or {}))
    c = cells[cells["pid"].isin(dev_pids) & cells["a4_row"].isin(dev_items) & cells["person_verified"]]
    w4 = b.w4.set_index("pid")
    n_dev_persons = len({p for p in dev_pids if p in set(b.w4["pid"])})
    rows = []
    for pid, g in c.groupby("pid"):
        ans = block_answers(b.w4_blocks[pid], set(g["k"]))
        for k in g["k"]:
            cv = str(w4.at[pid, f"QID9_{k}"]).strip() if pid in w4.index else ""
            rows.append((ans.get(k, "") or "", "" if cv in ("nan", "None") else cv))
    d = pd.DataFrame(rows, columns=["label", "code"])
    d["lab"] = d["label"].map(parse.code_purchase_label)
    has_l, has_c = d["label"].str.strip() != "", d["code"] != ""
    rep = {"scope": "dev pids x dev items only", "n_dev_persons": n_dev_persons,
           "n_dev_persons_verified_identity": int(c["pid"].nunique()), "n_dev_items": len(dev_items),
           "n_expected": int(len(d)), "both_missing": int((~has_l & ~has_c).sum()),
           "label_only": int((has_l & ~has_c).sum()), "code_only": int((~has_l & has_c).sum()),
           "label_unmapped": int((has_l & has_c & d["lab"].isna()).sum())}
    cmp_ = d[has_l & has_c & d["lab"].notna()]
    rep["compared"] = int(len(cmp_))
    rep["coverage"] = (rep["compared"] + rep["both_missing"]) / rep["n_expected"] if rep["n_expected"] else 0.0
    cmap, reasons = {}, []
    by_code = cmp_.groupby("code")["lab"].agg(["mean", "size"]) if len(cmp_) else pd.DataFrame(columns=["mean", "size"])
    for code, r in by_code.iterrows():
        if r["mean"] >= 0.99:
            cmap[str(code)] = 1.0
        elif r["mean"] <= 0.01:
            cmap[str(code)] = 0.0
    rep["codes_seen"] = sorted(map(str, by_code.index))
    rep["code_map"] = cmap
    unmapped_codes = [x for x in rep["codes_seen"] if x not in cmap]
    rep["unmapped_codes"] = unmapped_codes
    y_code = cmp_["code"].map(cmap)
    rep["class_counts_label"] = {"yes": int((cmp_["lab"] == 1).sum()), "no": int((cmp_["lab"] == 0).sum())}
    rep["disagree_label_yes_code_no"] = int(((cmp_["lab"] == 1) & (y_code == 0)).sum())
    rep["disagree_label_no_code_yes"] = int(((cmp_["lab"] == 0) & (y_code == 1)).sum())
    rep["cells_with_unmapped_code"] = int(y_code.isna().sum())
    agree = int((cmp_["lab"] == y_code).sum())
    rep["agree"] = agree
    rep["agreement"] = agree / rep["compared"] if rep["compared"] else 0.0
    dis = rep["disagree_label_yes_code_no"] + rep["disagree_label_no_code_yes"]
    if sorted(cmap.values()) != [0.0, 1.0]:
        reasons.append(f"code map must have exactly one Yes code and one No code, got {cmap}")
    if unmapped_codes:
        reasons.append(f"codes without a consistent label: {unmapped_codes}")
    for k in ("label_only", "code_only", "label_unmapped", "cells_with_unmapped_code"):
        if rep[k]:
            reasons.append(f"{k} = {rep[k]}")
    if min(rep["class_counts_label"].values()) < th["min_per_class"]:
        reasons.append(f"a class has fewer than {th['min_per_class']} compared cells")
    if rep["compared"] < th["min_cells"]:
        reasons.append(f"compared {rep['compared']} < min_cells {th['min_cells']}")
    if rep["coverage"] < th["min_coverage"]:
        reasons.append(f"coverage {rep['coverage']:.4f} < {th['min_coverage']}")
    if rep["compared"] and dis / rep["compared"] > th["max_disagreement_rate"]:
        reasons.append(f"disagreement rate {dis / rep['compared']:.4f} > {th['max_disagreement_rate']}")
    rep["thresholds"] = th
    rep["reasons"] = reasons
    rep["verified"] = not reasons
    return rep


def build_context(b: Bundle, cfg: dict, data_dir: str | Path, unlock_file: str | Path | None = None,
                  freeze_file: str | Path | None = None) -> tuple[Context, dict]:
    status: dict = {"lock_schema": LOCK_SCHEMA,
                    "data_provenance": {k: b.manifest.get(k) for k in ("repo_id", "revision", "resolved_sha")}}
    data_dir = Path(data_dir)
    if b.w4_blocks is None:
        raise I_MissingBlocks("wave_split chunks (wave4_Q_wave4_A) are required for product identity")
    # 1. canonical map (outcome-free)
    a4 = I.load_a4()
    cells, persons = I.build_canonical_map({p: b.w4_blocks[p] for p in b.w4["pid"] if p in b.w4_blocks}, a4)
    status["identity"] = {"persons": int(len(persons)), "persons_verified": int(persons["verified"].sum()),
                          "cells_ok": int((cells["status"] == "ok").sum()),
                          "k_equals_a4_index": int((cells["a4_row"] == cells["k"]).sum())}
    allow = cfg.get("allowlist") or DEFAULT_ALLOWLIST
    status["allowlist_overlap_with_w4_file"] = check_allowlist(allow, list(b.w4.columns))
    profiles, schema, decoding = build_profiles(b.w13, allow, b.catalog, None, b.raw_w1_labels, b.raw_w1_importids,
                                                cfg.get("w1_label_columns"))
    status["profile_decoding"] = decoding
    roles = assign_roles(sorted(b.w4["pid"]), cfg["split_salt"], cfg["split_fractions"])
    expected = {"schema": LOCK_SCHEMA, "revision": b.manifest.get("revision"), "data_sha256": data_sha256(b),
                "salt": cfg["split_salt"], "fractions": cfg["split_fractions"],
                "min_valid_per_role": cfg["min_valid_per_role"], "n_dev_products": cfg["n_dev_products"],
                "n_test_products": cfg["n_test_products"], "pids": sorted(b.w4["pid"])}
    # 2. lock by canonical item (validity counts only: non-empty code, no decoding)
    lock_path = data_dir / "split_lock.json"
    status["obsolete_lock_renamed_unopened"] = invalidate_obsolete_lock(lock_path)
    vcells = cells[cells["person_verified"]].merge(
        parse.target_codes(b.w4).rename(columns={"item": "k"})[["pid", "k", "code"]], on=["pid", "k"])
    vcells["valid"] = vcells["code"] != ""
    vcells["item"] = vcells["a4_row"].astype(int)
    cc = codes_complete_mask(b.w13, allow)
    prof_ok = set(cc.index[cc])
    if lock_path.exists():
        lock = read_json(lock_path)
        verify_lock(lock, expected)               # recomputed hash + data/config match; never rewritten
        status["lock"] = "loaded existing (verified)"
    else:
        v = vcells[vcells.valid & vcells.pid.isin(prof_ok)].assign(role=lambda d: d["pid"].map(roles))
        cnt = v.pivot_table(index="item", columns="role", values="pid", aggfunc="count", fill_value=0)
        for r in ROLES:
            if r not in cnt.columns:
                cnt[r] = 0
        elig = [int(i) for i in cnt.index if (cnt.loc[i, list(ROLES)] >= cfg["min_valid_per_role"]).all()]
        prods = choose_products(elig, cfg["split_salt"], cfg["n_dev_products"], cfg["n_test_products"])
        joint = {}
        for grp, key in (("dev", "dev_products"), ("test", "test_products")):
            w = vcells[vcells["item"].isin(prods[key])].pivot_table(index="pid", columns="item", values="valid", aggfunc="first")
            w = w.reindex(columns=prods[key])
            comp = set(w.index[w.notna().all(axis=1) & w.fillna(False).astype(bool).all(axis=1)]) & prof_ok
            for r in (f"{grp}_frame", f"{grp}_truth"):
                joint[r] = int(sum(1 for p in comp if roles.get(p) == r))
        if min(joint.values()) < cfg["min_valid_per_role"]:
            raise ValueError(f"joint eligibility below threshold: {joint}")
        meta = {k: expected[k] for k in ("revision", "data_sha256", "salt", "fractions", "min_valid_per_role",
                                         "n_dev_products", "n_test_products")}
        meta.update(schema=LOCK_SCHEMA, item_key="Table A4 row (canonical)", eligible_items=elig, joint_complete_counts=joint,
                    protocol_binding="separate protocol_freeze.json bound to lock_hash (lock never rewritten)")
        lock = make_lock(roles, prods, meta, LOCK_SCHEMA)
        verify_lock(lock, expected)
        write_lock(lock, lock_path, cfg.get("lock_summary_path"))
        status["lock"] = "created"
    status["joint_complete_counts"] = lock["meta"].get("joint_complete_counts")
    freeze_file = Path(freeze_file) if freeze_file else data_dir / "protocol_freeze.json"
    freeze = read_json(freeze_file) if freeze_file.exists() else None
    if cfg.get("protocol_sha256"):
        fp = freeze_problems(lock, freeze)
        if fp or freeze["protocol_sha256"] != cfg["protocol_sha256"]:
            raise ValueError(f"config protocol_sha256 set but freeze record invalid or different: {fp}")
    status["protocol"] = {"config_protocol_sha256": cfg.get("protocol_sha256"),
                          "freeze_record": None if not freeze else {k: freeze.get(k) for k in ("protocol_sha256", "date")},
                          "freeze_problems": freeze_problems(lock, freeze)}
    guard = OutcomeGuard(lock, unlock_file, freeze_file)
    status["test_unlocked"] = guard.unlocked
    # 3. dev-only linkage + coding
    dev_pids = set(lock["pids_by_role"]["dev_frame"]) | set(lock["pids_by_role"]["dev_truth"])
    link = verify_linkage_dev(b, cells, dev_pids, set(lock["products"]["dev_products"]), cfg.get("linkage"))
    status["linkage_dev"] = link
    gate_open = bool(link["verified"])
    if gate_open:
        # Before unlock, ONLY dev pids' answers are decoded; test answers are never turned into y.
        # Persons AND canonical items are restricted before any code is mapped to y (identity.decode_codes):
        # test and reserve products are never decoded, not even transiently.
        decode_pids = None if guard.unlocked else dev_pids
        decode_items = None if guard.unlocked else set(lock["products"]["dev_products"])
        y_long = I.remap_answers(b.w4, cells, link["code_map"], decode_pids, decode_items)
        unver = sorted(set(b.w4["pid"]) - set(persons.loc[persons["verified"], "pid"]))
        status["remap_accounting"] = {"persons_in_w4": int(b.w4["pid"].nunique()),
                                      "persons_decoded": int(y_long["pid"].nunique()),
                                      "decoded_scope": "all roles x all items (unlocked)" if guard.unlocked else "dev pids x dev items only",
                                      "persons_excluded_unverified_identity": len(unver),
                                      "cells_joined": int(len(y_long)),
                                      "cells_missing_answer": int(y_long["y"].isna().sum()),
                                      "note": "no row is dropped for missing/conflicting price tokens (QC1 Q4)"}
        if unver:
            LOG.warning("%d persons excluded: identity mapping not verified", len(unver))
    else:
        y_long = pd.DataFrame(columns=["pid", "item", "k", "code", "y"])
        LOG.warning("answer linkage NOT verified on dev: gate closed, no outcomes available")
    status["gate_open"] = gate_open
    # 4. price design from Table A4; dev-only empirical sensitivity
    grid = {int(r.a4_row): sorted(set(I.a4_grid(float(r.regular_price)))) for r in a4.itertuples()}
    # Duplicate-token policy (outcome-free; PROTOCOL §2): one assignment per (pid, key) from parse.price_cells:
    # identical repeated tokens count ONCE, conflicting repeats (two prices for one key) and missing keys are
    # EXCLUDED. Frequencies use dev pids only. TV is reported for the dev products and, separately, all 40 keys.
    def _emp(src):
        c, _ = parse.price_cells(b.raw_w4, src)
        c = c[c["pid"].isin(dev_pids)]
        ok = c[c["status"] == "ok"]
        probs, tvs = {}, {}
        for i, levels in grid.items():
            vc = ok[ok["index"] == i]["cents"].value_counts().reindex(levels, fill_value=0)
            pr = (vc / vc.sum()).to_numpy() if vc.sum() else np.full(len(levels), 1 / len(levels))
            probs[i] = pr.tolist()
            tvs[i] = float(0.5 * np.abs(pr - 1 / len(levels)).sum())
        # legacy diagnostic: every token counted (repeats twice, conflicts included), for reconciliation only
        t = I.token_order(b.raw_w4, src); t = t[t["pid"].isin(dev_pids)]
        tv_all_tokens = {}
        for i, levels in grid.items():
            vc = t[t["key"] == i]["cents"].value_counts().reindex(levels, fill_value=0)
            pr = (vc / vc.sum()).to_numpy() if vc.sum() else np.full(len(levels), 1 / len(levels))
            tv_all_tokens[i] = float(0.5 * np.abs(pr - 1 / len(levels)).sum())
        dvp = [int(j) for j in lock["products"]["dev_products"]]
        summ = {"policy": "one per (pid,key); identical repeats once; conflicts and missing excluded; dev pids only",
                "dev_pids": int(c["pid"].nunique()), "cells_ok": int(len(ok)),
                "cells_conflict_excluded": int((c["status"] == "conflict").sum()),
                "cells_missing_excluded": int((c["status"] == "missing").sum()),
                "tv_dev_products_max": max(tvs[j] for j in dvp), "tv_dev_products_median": float(np.median([tvs[j] for j in dvp])),
                "tv_all40_max": max(tvs.values()), "tv_all40_median": float(np.median(list(tvs.values()))),
                "tv_dev_products": {j: tvs[j] for j in dvp},
                "legacy_all_tokens_tv_dev_products_max": max(tv_all_tokens[j] for j in dvp),
                "legacy_all_tokens_tv_dev_products_median": float(np.median([tv_all_tokens[j] for j in dvp]))}
        return probs, summ
    emp, _s = _emp(cfg.get("price_grid_source", "randDollarsString_test"))
    alt_probs, alt_tv = {}, {}
    for src in ("randDollarsString_test", "randDollarsString"):
        if src not in b.raw_w4.columns:            # a missing candidate is reported, never guessed
            alt_tv[src] = {"error": "column absent"}
            continue
        alt_probs[src], alt_tv[src] = _emp(src)
    status["price_sensitivity"] = {"sources": alt_tv, "method": "self-normalised importance reweighting of the same "
                                   "synthetic decisions (PROTOCOL §2); no new model calls; never re-tuned; never primary"}
    status["price_design"] = {"design": "uniform over the 11 Table A4 levels (assumption A1, labelled)",
                              "sensitivity": "dev-pid empirical frequencies, one per (pid,key) (outcome-free, diagnostic)",
                              "tv_dev_products_max": _s["tv_dev_products_max"], "tv_dev_products_median": _s["tv_dev_products_median"],
                              "tv_all40_max": _s["tv_all40_max"], "tv_all40_median": _s["tv_all40_median"]}
    status["price_conditioned_inference"] = "DISABLED (E2 requires independent survey evidence)"
    products = {int(r.a4_row): {"category": r.category, "name": r.product} for r in a4.itertuples()}
    dev_items = lock["products"]["dev_products"]
    dev_prior = {}
    if gate_open:
        dy = guard.outcomes(y_long, {"dev_frame"}, set(dev_items)).dropna(subset=["y"])
        rate = dy.groupby("item")["y"].mean()
        dev_prior = {int(j): float(rate.drop(j).mean()) for j in dev_items if len(rate) > 1}
        # test products: mean rate of ALL dev products (dev_frame only). No test outcome is read.
        dev_prior.update({int(j): float(rate.mean()) for j in lock["products"]["test_products"] if len(rate)})
    ctx = Context(lock=lock, guard=guard, y_long=y_long, profiles=profiles, options=schema.options,
                  profiles_verified=bool(decoding["all_ok"]), codes_complete=prof_ok,
                  products=products, grid=grid,
                  regular_price={int(r.a4_row): float(r.regular_price) for r in a4.itertuples()},
                  grid_probs=(emp if cfg.get("price_probs") == "empirical_dev" else {}), dev_prior=dev_prior,
                  alt_price_probs=({} if cfg.get("price_sensitivity") is False else
                                   {f"empirical_dev:{k}": v for k, v in alt_probs.items()}),
                  gate_open=gate_open,
                  fingerprint={"data": stable_hash({k: v.get("sha256") for k, v in b.manifest.get("files", {}).items()}),
                               "lock": lock["lock_hash"], "price_probs": cfg.get("price_probs", "uniform"),
                               "lock_schema": LOCK_SCHEMA})
    return ctx, status


class I_MissingBlocks(RuntimeError):
    pass
