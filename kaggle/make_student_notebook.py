"""S3 Kaggle notebook: frozen BitNet b1.58 2B4T body + distilled joint head (student/run_student.py).
Dataset `bitjudge-student` must hold: st_train/st_val/st_eval_rt/st_eval_gb.jsonl, student.py, run_student.py,
joint_schema_model.py, run_clef.py, di_adapter.py. Usage: python3 make_student_notebook.py
"""
import json
import pprint
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "notebook_student"

CFG = {
    "device_fp32": "cuda:1", "eval_sets": ["rt", "gb"], "temps": [1, 2, 3, 4], "epochs": 3, "lr": 2e-4,
    "batch": 8, "seed": 0, "agree_n": 50, "agree_min_cos": 0.995,
    "hard_stop_hours": 3.9,            # operator approved full-data run 2026-10-04 (week total ~24h of 30h)
    "train_reserve_min": 30, "predict_reserve_min": 10,
    "body_dtype": "fp32",              # agreement stage already measured in v3: fp16 50/50 non-finite -> fp32
    "pins": {"transformers": "5.18.0"},
}

CELLS = [
    "# ---- CFG (single source of truth; asserted) ----\n"
    f"CFG = {pprint.pformat(CFG, sort_dicts=False)}\n"
    "import time\nT0 = time.time()\nassert CFG['temps'] == [1, 2, 3, 4] and CFG['hard_stop_hours'] <= 3.9 and CFG['body_dtype'] == 'fp32'\nprint('CFG ok')",
    """# ---- env: GPUs, disk, data (fail fast) ----
import os, sys, json, shutil, subprocess, time
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
DATA = next((d for d, _, f in os.walk("/kaggle/input") if "st_train.jsonl" in f), None)
assert DATA, list(os.walk("/kaggle/input"))[:5]
for f in ["st_train.jsonl", "st_val.jsonl", "st_eval_rt.jsonl", "st_eval_gb.jsonl", "student.py", "run_student.py",
          "joint_schema_model.py", "run_clef.py", "di_adapter.py"]:
    assert os.path.exists(f"{DATA}/{f}"), f"missing {f}"
counts = {f: sum(1 for _ in open(f"{DATA}/{f}")) for f in ["st_train.jsonl", "st_val.jsonl", "st_eval_rt.jsonl", "st_eval_gb.jsonl"]}
print(counts); assert counts["st_eval_rt.jsonl"] == 2700 and counts["st_eval_gb.jsonl"] == 412
os.makedirs("/kaggle/tmp", exist_ok=True); free = shutil.disk_usage("/kaggle/tmp").free / 1e9; print("free /kaggle/tmp GB", round(free))
assert free > 120, "need ~80 GB for the hidden-state cache"
""",
    """# ---- deps ----
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CFG['pins']['transformers']}", "accelerate>=1.10"],
                   capture_output=True, text=True); print(r.stderr[-1500:])
import torch, transformers
assert transformers.__version__ == CFG["pins"]["transformers"] and torch.cuda.device_count() == 2
print("torch", torch.__version__, "transformers", transformers.__version__)
""",
    """# ---- staged run on both GPUs ----
import json as _j
cfg = dict(CFG, data=DATA, out="/kaggle/working/student", cache="/kaggle/tmp/cache", t0=T0)
def run(*args, wait=True):
    p = subprocess.Popen([sys.executable, f"{DATA}/run_student.py", *args], cwd=DATA)
    if wait:
        assert p.wait() == 0, f"stage {args[0]} failed"
    return p
# 1) body dtype: fixed to fp32 (v3 agreement stage: fp16 non-finite on 50/50; prereg addendum C)
os.makedirs("/kaggle/working/student", exist_ok=True)
# 2) cache on both GPUs; train budget derived from what remains
deadline = T0 + CFG["hard_stop_hours"] * 3600
cache_end = deadline - 60 * (CFG["train_reserve_min"] + CFG["predict_reserve_min"])
print(f"body {cfg['body_dtype']}; caching (val+eval first, then train) until {(cache_end - T0) / 60:.0f} min", flush=True)
ps = [run("cache", _j.dumps(cfg), str(k), "2", f"cuda:{k}", str(cache_end), wait=False) for k in (0, 1)]
assert all(p.wait() == 0 for p in ps), "cache stage failed"
run("fix", _j.dumps(cfg))
for k in (0, 1): print(open(f"/kaggle/tmp/cache/shard{k}.json").read())
# 3) T sweep, two temperatures per GPU
ps = [run("train", _j.dumps(cfg), "1,3", "cuda:0", wait=False), run("train", _j.dumps(cfg), "2,4", "cuda:1", wait=False)]
assert all(p.wait() == 0 for p in ps), "train stage failed"
# 4) select T on val KL (no gold) and predict
run("predict", _j.dumps(cfg), "cuda:0")
print(open("/kaggle/working/student/selection.json").read())
print(f"S3 wall {(time.time() - T0) / 60:.1f} min")
""",
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": c.splitlines(keepends=True)} for c in CELLS],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (OUT / "bitjudge_student.ipynb").write_text(json.dumps(nb, indent=1))
    (OUT / "kernel-metadata.json").write_text(json.dumps({
        "id": "shubhamsuneja/bitjudge-lanea", "title": "bitjudge-lanea", "code_file": "bitjudge_student.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": ["shubhamsuneja/bitjudge-student"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
