"""pid-level splits (shared across all waves) and outcome-blind product selection, with a lock.

Roles: dev_frame / dev_truth (method development, prompt and weight selection) and test_frame /
test_truth (locked; sampled people come only from *_frame, the estimand is computed on *_truth).
Assignment is a deterministic function of (salt, pid): independent of file row order.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import atomic_write_json, stable_hash, unit_uniform

ROLES = ("dev_frame", "dev_truth", "test_frame", "test_truth")


def assign_roles(pids, salt: str, fractions: dict[str, float]) -> pd.Series:
    if abs(sum(fractions.values()) - 1) > 1e-9 or set(fractions) != set(ROLES):
        raise ValueError("fractions must cover all roles and sum to 1")
    edges, acc = [], 0.0
    for r in ROLES:
        acc += fractions[r]
        edges.append((acc, r))
    out = {}
    for pid in pids:
        u = unit_uniform("split", salt, str(pid))
        out[str(pid)] = next(r for e, r in edges if u < e)
    return pd.Series(out, name="role").sort_index()


def eligible_products(item_counts: pd.DataFrame, min_valid_per_role: int, n_items: int = 40) -> list[int]:
    """Outcome-blind eligibility: count of non-missing answers per (item, role) >= threshold.

    item_counts: index item, columns roles, values = number of valid (non-missing) answers.
    Uses no Yes/No information.
    """
    ok = (item_counts[list(ROLES)] >= min_valid_per_role).all(axis=1)
    return sorted(int(i) for i in item_counts.index[ok] if 1 <= int(i) <= n_items)


def choose_products(eligible: list[int], salt: str, n_dev: int, n_test: int) -> dict[str, list[int]]:
    order = sorted(eligible, key=lambda i: unit_uniform("product", salt, i))
    if len(order) < n_dev + n_test:
        raise ValueError(f"only {len(order)} eligible products for {n_dev}+{n_test}")
    return {"dev_products": sorted(order[:n_dev]), "test_products": sorted(order[n_dev:n_dev + n_test]),
            "reserve_products": sorted(order[n_dev + n_test:])}


LOCK_SCHEMA = "v3-canonical-a4"
HASH_EXCLUDE = ("lock_hash", "created_utc")          # everything else is covered by lock_hash
PRODUCT_KEYS = ("dev_products", "test_products", "reserve_products")


class LockError(AssertionError):
    pass


def lock_payload(lock: dict) -> dict:
    return {k: v for k, v in lock.items() if k not in HASH_EXCLUDE}


def compute_lock_hash(lock: dict) -> str:
    """sha256 of the canonical JSON (sorted keys) of the whole lock except lock_hash/created_utc."""
    return stable_hash(lock_payload(lock))


def make_lock(roles: pd.Series, products: dict[str, list[int]], meta: dict, schema: str = LOCK_SCHEMA) -> dict:
    by_role = {r: sorted(roles.index[roles == r].tolist()) for r in ROLES}
    lock = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "schema": schema,
        "meta": meta,
        "role_sizes": {r: len(v) for r, v in by_role.items()},
        "role_hashes": {r: stable_hash(v) for r, v in by_role.items()},
        "products": {k: sorted(int(i) for i in products.get(k, [])) for k in PRODUCT_KEYS},
        "pids_by_role": by_role,
    }
    lock["lock_hash"] = compute_lock_hash(lock)
    return lock


def write_lock(lock: dict, path: str | Path, public_summary_path: str | Path | None = None) -> None:
    """Full lock (with pid lists) goes to the data dir (outside git); a pid-free summary may be committed.
    Never overwrites an existing lock file (even one with the same hash)."""
    path = Path(path)
    verify_lock(lock)
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("lock_hash") != lock["lock_hash"] or compute_lock_hash(old) != old.get("lock_hash"):
            raise RuntimeError(f"refusing to overwrite existing lock {path} with a different or invalid split")
        return
    atomic_write_json(path, lock)
    if public_summary_path:
        atomic_write_json(public_summary_path, {k: v for k, v in lock.items() if k != "pids_by_role"})


def lock_problems(lock: dict, expected: dict | None = None) -> list[str]:
    """All integrity problems of a lock (empty list = valid).

    Structural: recomputed lock_hash; schema; all four roles present; no duplicate pid within a role;
    roles disjoint; role sizes and hashes; product lists ints in 1..40, unique, pairwise disjoint.
    ``expected`` (from the current data/config) adds: schema, revision, data_sha256, salt, fractions,
    min_valid_per_role, n_dev/n_test, pid universe and role assignment reproducible from (salt, pid)."""
    p: list[str] = []
    for k in ("schema", "meta", "role_sizes", "role_hashes", "products", "pids_by_role", "lock_hash"):
        if k not in lock:
            p.append(f"missing field {k}")
    if p:
        return p
    if compute_lock_hash(lock) != lock["lock_hash"]:
        p.append("lock_hash does not match the recomputed hash (edited or stale lock)")
    by_role = lock["pids_by_role"]
    if set(by_role) != set(ROLES):
        p.append(f"roles {sorted(by_role)} != {list(ROLES)}")
    seen: set = set()
    for r in ROLES:
        lst = list(by_role.get(r, []))
        if len(set(lst)) != len(lst):
            p.append(f"duplicate pid within role {r}")
        if seen & set(lst):
            p.append(f"role {r} overlaps earlier roles")
        seen |= set(lst)
        if lock["role_sizes"].get(r) != len(lst):
            p.append(f"role size mismatch for {r}")
        if stable_hash(sorted(lst)) != lock["role_hashes"].get(r):
            p.append(f"role hash mismatch for {r}")
    prods = lock["products"]
    allp = []
    for k in PRODUCT_KEYS:
        v = prods.get(k)
        if not isinstance(v, list) or not all(isinstance(i, int) and 1 <= i <= 40 for i in v):
            p.append(f"products.{k} must be a list of ints in 1..40")
            continue
        if len(set(v)) != len(v):
            p.append(f"duplicate item in products.{k}")
        allp += v
    if len(set(allp)) != len(allp):
        p.append("dev/test/reserve products overlap")
    if "schema" in lock["meta"] and lock["meta"]["schema"] != lock["schema"]:
        p.append("meta.schema differs from schema")
    if expected:
        meta = lock["meta"]
        if lock["schema"] != expected.get("schema", LOCK_SCHEMA):
            p.append(f"schema {lock['schema']!r} != {expected.get('schema', LOCK_SCHEMA)!r}")
        for k in ("revision", "data_sha256", "salt", "fractions", "min_valid_per_role", "n_dev_products", "n_test_products"):
            if k in expected and meta.get(k) != expected[k]:
                p.append(f"meta.{k} differs from current data/config")
        if len(prods.get("dev_products", [])) != expected.get("n_dev_products", len(prods.get("dev_products", []))):
            p.append("number of dev products differs from config")
        if len(prods.get("test_products", [])) != expected.get("n_test_products", len(prods.get("test_products", []))):
            p.append("number of test products differs from config")
        if "pids" in expected:
            if set(expected["pids"]) != seen:
                p.append("pid universe differs from current data")
            elif "salt" in expected and "fractions" in expected:
                again = assign_roles(sorted(expected["pids"]), expected["salt"], expected["fractions"])
                if any(again[pid] != r for r in ROLES for pid in by_role[r]):
                    p.append("role assignment not reproducible from (salt, pid)")
    return p


def verify_lock(lock: dict, expected: dict | None = None) -> None:
    probs = lock_problems(lock, expected)
    if probs:
        raise LockError("invalid split lock: " + "; ".join(probs))


def sample_pids(frame: list[str], n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    frame = sorted(frame)
    idx = rng.choice(len(frame), size=n, replace=False)
    return [frame[i] for i in sorted(idx)]
