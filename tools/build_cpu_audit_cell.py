"""Write dist/colab_cpu_audit_cell.py: the minimal CPU audit as ONE copy-paste Colab cell.

The project code travels as ONE base64 line (the same bytes as dist/scr_bundle.zip) with its sha256; the
cell refuses to run if the hash differs. Everything else in the cell is plain, reviewable Python. The cell
logic is the same as notebooks/colab_cpu_audit.ipynb (shared source: tools/build_cpu_audit_notebook.CELLS).
Public dataset only, anonymous download at the pinned revision; no Drive, no secrets, no model.
"""
from __future__ import annotations

import base64
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_cpu_audit_notebook import CELLS          # noqa: E402
from build_notebook import make_bundle, secrets_scan, write_lf   # noqa: E402

HEADER = '''# ==== Twin-2K-500 minimal CPU audit — ONE Colab cell ====
# Paste into a fresh Colab CPU runtime and run. Public data at revision f883165a only (anonymous).
# No Drive, no secrets, no model, no pilot. Prints an aggregate summary and saves/downloads one ZIP,
# also when a step fails. The BUNDLE line below is base64 of scr_bundle.zip (sha256 checked before use);
# its source is the repo's src/, configs/, fixtures/, tests/ (listing + per-file sha256: dist/bundle_sync.json).
'''


def build() -> tuple[Path, str]:
    bundle = make_bundle()
    sha = hashlib.sha256(bundle).hexdigest()
    body = "\n".join(c.replace("@@B64@@", base64.b64encode(bundle).decode()).replace("@@SHA@@", sha) for c in CELLS)
    out = ROOT / "dist" / "colab_cpu_audit_cell.py"
    write_lf(out, HEADER + body)
    if secrets_scan(bundle, out.read_text(encoding="utf-8")):
        raise SystemExit("secret-like strings in cell")
    compile(out.read_text(encoding="utf-8"), str(out), "exec")
    cell_sha = hashlib.sha256(out.read_bytes()).hexdigest()
    write_lf(ROOT / "dist" / "colab_cpu_audit_cell.sha256", f"{cell_sha}  colab_cpu_audit_cell.py\n{sha}  scr_bundle.zip (embedded)\n")
    print(out, "cell sha256", cell_sha, "bundle sha256", sha)
    return out, cell_sha


if __name__ == "__main__":
    build()
