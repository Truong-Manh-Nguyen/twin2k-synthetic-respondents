"""Executes the Colab notebook end-to-end on CPU in fixture+mock mode, twice (restart test).
Software test only: fixture data are synthetic and the backend is a mock."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")


@pytest.mark.slow
def test_notebook_fixture_mock_twice(tmp_path, monkeypatch):
    from nbclient import NotebookClient
    monkeypatch.setenv("SCR_DATA_MODE", "fixture")
    monkeypatch.setenv("SCR_BACKEND", "mock")
    monkeypatch.setenv("SCR_USE_DRIVE", "0")
    monkeypatch.setenv("SCR_RUN_GPU_PILOT", "0")
    monkeypatch.setenv("SCR_WORK", str(tmp_path / "w"))
    for _ in range(2):
        nb = nbformat.read(ROOT / "notebooks" / "pilot_colab.ipynb", as_version=4)
        NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}).execute()
    log = [json.loads(l) for l in open(tmp_path / "w" / "outputs" / "notebook_log.jsonl")]
    res = [r for r in log if r["event"] == "resume_check"]
    assert len(res) == 2 and all(r["new_generate_calls"] == 0 and r["identical_estimates"] for r in res)
    pilots = [r for r in log if r["event"] == "pilot_done"]
    assert pilots[0]["n_decision_records"] == pilots[1]["n_decision_records"]
    locks = {r["lock_hash"] for r in log if r["event"] == "prepare"}
    assert len(locks) == 1


def test_notebook_bundle_in_sync_with_repo_and_no_secrets():
    """Embedded bundle == dist/scr_bundle.zip == current repo files; secret scan clean and effective."""
    import base64
    import hashlib
    import re
    sys.path.insert(0, str(ROOT / "tools"))
    import build_notebook as B
    nb = (ROOT / "notebooks" / "pilot_colab.ipynb").read_text()
    m = re.search(r'BUNDLE_B64 = \\?"([A-Za-z0-9+/=]+)', nb)
    emb = base64.b64decode(m.group(1))
    assert emb == (ROOT / "dist" / "scr_bundle.zip").read_bytes()
    assert hashlib.sha256(emb).hexdigest() in nb
    assert emb == B.make_bundle(), "notebook is stale: run tools/build_notebook.py"
    assert B.secrets_scan(emb, nb) == []
    assert B.secrets_scan(emb, nb + 'HF_TOKEN = "hf_' + "a" * 34 + '"')      # scanner does fire
    cpu = (ROOT / "notebooks" / "colab_cpu_audit.ipynb").read_text()
    assert hashlib.sha256(emb).hexdigest() in cpu and B.secrets_scan(emb, cpu) == []
    assert "drive.mount" not in cpu and "userdata" not in cpu


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["fixture", "broken"])
def test_cpu_audit_notebook_always_exports(tmp_path, monkeypatch, mode):
    """Minimal Colab CPU audit: aggregate ZIP is produced on success AND when a step fails."""
    import zipfile
    from nbclient import NotebookClient
    monkeypatch.setenv("SCR_DATA_MODE", mode)          # 'broken' -> data step fails on purpose
    monkeypatch.setenv("SCR_WORK", str(tmp_path / "w"))
    nb = nbformat.read(ROOT / "notebooks" / "colab_cpu_audit.ipynb", as_version=4)
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}).execute()
    zips = list((tmp_path / "w").glob("runs/*/cpu_audit_*.zip"))
    assert len(zips) == 1
    names = set(zipfile.ZipFile(zips[0]).namelist())
    st = json.loads(zipfile.ZipFile(zips[0]).read("prepare_status.json"))
    assert {"prepare_status.json", "run_log.jsonl", "SUMMARY.json", "external_checks.csv",
            "profile_decoding_fields.csv", "external_prepare_checks.csv"} <= names   # always, even on failure
    assert not any("split_lock" in n or n.endswith(".parquet") for n in names)
    if mode == "fixture":
        assert {"external_checks.csv", "profile_decoding_fields.csv", "linkage_dev.json"} <= names
        assert st["prepare"]["gate_open"] and st["profile_decoding_summary"]["n_fields_ok"] == 14
        assert "pids_by_role" not in json.dumps(st)
    else:
        assert st["errors"] and st["errors"][0]["step"] in ("data", "audit")
        import pandas as pd, io
        dec = pd.read_csv(io.BytesIO(zipfile.ZipFile(zips[0]).read("profile_decoding_fields.csv")))
        assert len(dec) == 14 and set(dec["verdict"]) == {"NOT_RUN"}


@pytest.mark.slow
def test_cpu_audit_repeated_runs_do_not_mix(tmp_path, monkeypatch):
    """A failing run after a successful one (same work folder) must not ship the earlier run's files."""
    import io, zipfile
    import pandas as pd
    from nbclient import NotebookClient
    monkeypatch.setenv("SCR_WORK", str(tmp_path / "w"))
    for mode in ("fixture", "broken"):
        monkeypatch.setenv("SCR_DATA_MODE", mode)
        nb = nbformat.read(ROOT / "notebooks" / "colab_cpu_audit.ipynb", as_version=4)
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}).execute()
    runs = sorted((tmp_path / "w" / "runs").iterdir())
    assert len(runs) == 2
    z = zipfile.ZipFile(next(runs[1].glob("cpu_audit_*.zip")))
    dec = pd.read_csv(io.BytesIO(z.read("profile_decoding_fields.csv")))
    assert set(dec["verdict"]) == {"NOT_RUN"} and "linkage_dev.json" not in z.namelist()
    st = json.loads(z.read("prepare_status.json"))
    assert st["data_mode"] == "broken" and st["errors"]
