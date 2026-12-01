"""Execute a generated round-2 notebook's cells locally on CPU with tiny slices (run under /opt/clef-venv/bin/python).
Substitutions only redirect devices/paths and shrink sizes; the orchestration logic itself is executed unmodified.
Usage: python r2_orchestration_smoke.py <ternary|control> <workdir> [force_rules]
  force_rules: shrink the time cap so rule 1 and rule 2 branches are exercised too.
"""
import glob
import json
import sys
from pathlib import Path

arm, work = sys.argv[1], Path(sys.argv[2])
force = len(sys.argv) > 3
work.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent
nb = json.load(open(glob.glob(str(HERE / f"notebook_r2_{arm}" / "*.ipynb"))[0]))
src = ["".join(c["source"]) for c in nb["cells"]]
data = str(HERE / "r2_dataset")
c1 = src[1].replace('next((d for d, _, f in os.walk("/kaggle/input") if "r2_run.py" in f), None)', repr(data))
c1 = c1.replace('assert free > 300', 'pass  # (local smoke: disk check skipped)')
c1 = c1.replace('["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"]', '["echo", "(no GPU locally)"]')
c1 = c1.replace('print(n); assert n ==', 'print(n); _expected =')  # full-size counts still printed
c3 = (src[3].replace('"cuda:0"', '"cpu"').replace('"cuda:1"', '"cpu"').replace("f\"cuda:{k}\"", '"cpu"')
      .replace('"/kaggle/working/r2"', repr(str(work / "out")))
      .replace('"/kaggle/tmp/r2cache"', repr(str(work / "cache"))))
c3 = c3.replace("os.makedirs(OUT, exist_ok=True)",
                "cfg['limit'] = 6\ncfg['agree_n'] = 2\ncfg['stageL_train_n'] = 3\ncfg['agree_devices'] = ['cpu', 'cpu']\nos.makedirs(OUT, exist_ok=True)")
g = {"__name__": "__main__"}
exec(src[0], g)
g["CFG"]["gate_predict_min"] = 0.5
if force:   # pretend epochs are long so the 'left < needed' branch (rule 1) fires; real tiny training takes seconds
    g["CFG"]["epoch_min"], g["CFG"]["cap_hours"] = 2.6, 0.75   # CPU caching ~28 min -> rule 1, then rule 2
else:
    g["CFG"]["epoch_min"], g["CFG"]["cap_hours"] = 0.05, 2.0
exec(c1, g)
import torch  # noqa: E402  (cell 2 = pip/version checks; only the torch import is needed locally)
g["torch"] = torch
exec(c3, g)
print("ORCHESTRATION SMOKE OK", arm, "force_rules" if force else "")
