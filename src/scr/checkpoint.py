"""Append-only JSONL checkpoints keyed by a unique record key; fail-closed.

Load rules:
* un-terminated last line (torn write) -> the file is truncated back to the last complete line
  before any append (repair logged in ``repairs``); the torn record is simply regenerated;
* corrupt *complete* line anywhere -> CheckpointError (fail closed, no silent skip);
* duplicate key with identical content -> counted; with conflicting content -> CheckpointError.
Append rules: the whole batch is validated against existing keys AND within itself before anything is
written; identical repeats are ignored (counted), any conflicting content raises and writes nothing.
A sidecar ``<file>.meta.json`` stores a run fingerprint (model, resolved model revision,
prompt version, data manifest, config hash). Opening with a different fingerprint raises, so results of different runs never mix.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


class CheckpointError(RuntimeError):
    pass


def _canon(r: dict) -> str:
    return json.dumps(r, sort_keys=True, default=str)


class JsonlStore:
    def __init__(self, path: str | Path, fingerprint: dict | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: dict[str, dict] = {}
        self.n_duplicates = 0
        self.repairs: list[str] = []
        self._check_fingerprint(fingerprint)
        if self.path.exists():
            self._load()

    def _check_fingerprint(self, fp: dict | None) -> None:
        meta = self.path.with_suffix(self.path.suffix + ".meta.json")
        if fp is None:
            return
        if meta.exists():
            old = json.loads(meta.read_text())
            if old != json.loads(_canon(fp)):
                diff = sorted(k for k in set(old) | set(fp) if old.get(k) != fp.get(k))
                raise CheckpointError(f"checkpoint {self.path} belongs to a different run (fields: {diff})")
        else:
            if self.path.exists() and self.path.stat().st_size > 0:
                raise CheckpointError(f"checkpoint {self.path} has records but no fingerprint")
            meta.write_text(_canon(fp) + "\n")

    def _load(self) -> None:
        data = self.path.read_bytes()
        if data and not data.endswith(b"\n"):
            cut = data.rfind(b"\n") + 1
            with open(self.path, "r+b") as f:
                f.truncate(cut)
                f.flush()
                os.fsync(f.fileno())
            self.repairs.append(f"truncated torn tail of {len(data) - cut} bytes")
            data = data[:cut]
        for ln, line in enumerate(data.decode("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                key = r["key"]
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                raise CheckpointError(f"corrupt line {ln} in {self.path}: {type(e).__name__}") from e
            if key in self.records:
                if _canon(self.records[key]) != _canon(r):
                    raise CheckpointError(f"conflicting duplicate key at line {ln}: {key}")
                self.n_duplicates += 1
                continue
            self.records[key] = r

    def has(self, key: str) -> bool:
        return key in self.records

    def append_many(self, recs: list[dict]) -> int:
        """Validate the WHOLE batch before writing anything (fail closed):
        a record whose key already exists, or repeats within the batch, is skipped only if its content is
        identical; any conflicting content raises CheckpointError and nothing from the batch is written."""
        new: list[dict] = []
        batch: dict[str, str] = {}
        for r in recs:
            if not isinstance(r, dict) or not isinstance(r.get("key"), str) or not r["key"]:
                raise CheckpointError("record without a string key")
            k, c = r["key"], _canon(r)
            if k in self.records:
                if _canon(self.records[k]) != c:
                    raise CheckpointError(f"conflicting append for existing key {k!r}; nothing written")
                self.n_duplicates += 1
                continue
            if k in batch:
                if batch[k] != c:
                    raise CheckpointError(f"conflicting duplicate key {k!r} within batch; nothing written")
                self.n_duplicates += 1
                continue
            batch[k] = c
            new.append(r)
        if not new:
            return 0
        with open(self.path, "a", encoding="utf-8") as f:
            for r in new:
                f.write(batch[r["key"]] + "\n")
            f.flush()
            os.fsync(f.fileno())
        for r in new:
            self.records[r["key"]] = json.loads(batch[r["key"]])
        return len(new)

    def values(self) -> list[dict]:
        return list(self.records.values())

    def size_bytes(self) -> int:
        return self.path.stat().st_size if self.path.exists() else 0
