"""Shared fixtures. All data here are SYNTHETIC (fixtures/make_fixtures.py): software tests only."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "fixtures"))


@pytest.fixture(scope="session")
def fx_dir(tmp_path_factory):
    import make_fixtures
    d = tmp_path_factory.mktemp("fx")
    make_fixtures.main(str(d), n=320, seed=11)
    return d


@pytest.fixture(scope="session")
def bundle(fx_dir):
    from scr import data as D
    return D.load_bundle(D.manifest_from_local(fx_dir))


@pytest.fixture(scope="session")
def cfg():
    import yaml
    c = yaml.safe_load(open(ROOT / "configs" / "experiment_v1.yaml"))
    c["lock_summary_path"] = None
    c["min_valid_per_role"] = 20
    return c


@pytest.fixture()
def ctx(bundle, cfg, tmp_path):
    from scr.prepare import build_context
    c, status = build_context(bundle, cfg, tmp_path)
    return c
