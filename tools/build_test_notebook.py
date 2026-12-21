"""Build notebooks/twin2k_test_L4.ipynb: self-contained Colab notebook for the v1.7 TEST stage (code embedded as
base64, sha256-checked). No Drive, no token. Data: anonymous download of the pinned Hub revision."""
import base64, hashlib, json, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
FILES = ["dist/scr_bundle.zip", "tools/analyze_llm.py", "tools/analyze_llm_dev.py", "tools/llm_dev_extra.py"]


def code(src): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
def md(src): return {"cell_type": "markdown", "metadata": {}, "source": src}


def main():
    emb = {}
    for f in FILES:
        b = (R / f).read_bytes()
        emb[f] = (base64.b64encode(b).decode(), hashlib.sha256(b).hexdigest())
    cells = [md("# twin2k TEST stage (protocol v1.7 §7c)\nRun top to bottom on an **L4** runtime. Steps 1–5 read dev data only. "
                "Step 6 writes the author's freeze and unlock records (only after the checks pass). Step 7 starts the test run "
                "and needs the frozen protocol file, which is not in this repository, at `/content/PROTOCOL.md`.\n"
                "Code embedded below (sha256-checked); no Drive, no token.\n" +
                "\n".join(f"* `{f}` sha256 `{h}`" for f, (_, h) in emb.items()))]
    cells.append(code("""%%bash
# 1. Environment: vLLM in its own venv (/content/v), as in the main dev run
set -e; cd /content
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip -q install uv
[ -x /content/v/bin/python ] || uv venv /content/v --python 3.12 -q
uv pip install -q --python /content/v/bin/python "vllm==0.35.0" "pandas==2.2.3" pyyaml pyarrow scipy xgboost scikit-learn huggingface_hub
/content/v/bin/python -c "import vllm, pandas, xgboost, sklearn; print('env ok', vllm.__version__, pandas.__version__, xgboost.__version__, sklearn.__version__)"
"""))
    lines = ["# 2. Write the embedded code and check sha256", "import base64, hashlib, pathlib, zipfile, shutil", "E = {}"]
    for f, (b, h) in emb.items():
        lines.append(f"E[{f!r}] = ({b!r}, {h!r})")
    lines += ["root = pathlib.Path('/content/main_code'); shutil.rmtree(root, ignore_errors=True); root.mkdir()",
              "for f, (b, h) in E.items():",
              "    data = base64.b64decode(b); assert hashlib.sha256(data).hexdigest() == h, f",
              "    p = pathlib.Path('/content') / pathlib.Path(f).name; p.write_bytes(data)",
              "zipfile.ZipFile('/content/scr_bundle.zip').extractall(root)",
              "(root / 'tools').mkdir(exist_ok=True)",
              "for f in E:",
              "    if f.startswith('tools/'): shutil.copy('/content/' + pathlib.Path(f).name, root / 'tools')",
              "print('code ok', sorted(p.name for p in root.iterdir()))"]
    cells.append(code("\n".join(lines)))
    cells.append(code("""%%bash
# 3. Data (anonymous, pinned revision), structural audit, prepare (dev only; test stays locked)
set -e; cd /content/main_code; export PYTHONUTF8=1 PYTHONPATH=src; V=/content/v/bin/python; W=/content/twin2k500_scr
mkdir -p $W/data
[ -f $W/data/manifest.json ] || $V -c "from scr.data import fetch_minimal; fetch_minimal('$W/data', token=False)"
$V -m scr.cli audit --data-dir $W/data --out /content/audit_out --expect-external --strict | tail -3
$V -m scr.cli prepare --data-dir $W/data --out /content/prep_out > /dev/null
$V -c "import json; s=json.load(open('/content/prep_out/prepare_status.json')); l=json.load(open('$W/data/split_lock.json')); print('lock', l['lock_hash'], 'gate', s['gate_open'], 'test_unlocked', s['test_unlocked'], 'decoding', s['profile_decoding']['all_ok'])"
"""))
    cells.append(code("""# 4. Main dev results (from the dev notebook's printed base64; sha256 recorded after the dev run)
import base64, hashlib, tarfile, pathlib
DEV_B64 = ""   # filled in from the dev notebook output
data = base64.b64decode(DEV_B64)
assert hashlib.sha256(data).hexdigest() == "d68efcfaaa2323e70171eb32e9eb437e22828d0b1e04e15dbbd77778b0754320"
pathlib.Path('/content/main_dev_results.tar.xz').write_bytes(data)
out = pathlib.Path('/content/dev_in'); out.mkdir(exist_ok=True)
with tarfile.open('/content/main_dev_results.tar.xz') as t:
    t.extractall(out)
print(sorted(str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()))
"""))
    cells.append(code("""%%bash
# 5. Dev baselines with the v1.7 arms (CPU, dev only) and the frozen dev tuning record
set -e; cd /content/main_code; export PYTHONUTF8=1 PYTHONPATH=src; V=/content/v/bin/python; W=/content/twin2k500_scr
D=$(dirname $(find /content/dev_in -name dev_main_llm_estimates.csv | head -1)); echo "dev dir: $D"
[ -f $D/dev_v17_baselines.csv ] || $V -m scr.cli baselines-v17 --data-dir $W/data --out $D | tail -2
$V tools/analyze_llm.py --dev $D --lock $W/data/split_lock.json --write-frozen /content/dev_tuning_v17.json
sha256sum /content/dev_tuning_v17.json; cat /content/dev_tuning_v17.json | head -c 4000
"""))
    cells.append(code("""# 6. Author records, ONLY after the checks pass (filled in on the author's instruction)
RECORDS = None
"""))
    cells.append(code("""%%bash
# 7. Start the TEST run in the background (checkpointed; re-run this cell to resume)
cd /content/main_code; export PYTHONUTF8=1 PYTHONPATH=src; W=/content/twin2k500_scr
nohup /content/v/bin/python -u -m scr.cli main-test --data-dir $W/data --approval $W/data/MAIN_TEST_APPROVAL.json \\
  --protocol /content/PROTOCOL.md --out /content/test_out --ckpt-dir /content/test_ckpt > /content/test.log 2>&1 &
sleep 60; tail -5 /content/test.log
"""))
    cells.append(code("""%%bash
# 8. Progress
tail -3 /content/test.log; ls -la /content/test_out 2>/dev/null; wc -l /content/test_ckpt/*/*/test/*.jsonl 2>/dev/null
"""))
    cells.append(code("""%%bash
# 9. Pre-specified test analysis (frozen dev weights) and a compact archive of the results
set -e; cd /content/main_code; export PYTHONUTF8=1 PYTHONPATH=src
D=$(dirname $(find /content/dev_in -name dev_main_llm_estimates.csv | head -1))
/content/v/bin/python tools/analyze_llm.py --dev $D --test /content/test_out --lock /content/twin2k500_scr/data/split_lock.json \\
  --frozen /content/dev_tuning_v17.json --out /content/test_analysis
cd /content && tar -cJf test_results.tar.xz test_out test_analysis dev_tuning_v17.json && sha256sum test_results.tar.xz
"""))
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "machine_shape": "hm", "provenance": []},
          "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 0}
    out = R / "notebooks" / "twin2k_test_L4.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest(), out.stat().st_size)


if __name__ == "__main__":
    main()
