"""Round-2 Kaggle notebooks (FOLLOWUP_BRIEF.md): one kernel per arm, dataset `bitjudge-r2-data`.
Usage: python3 make_r2_notebook.py   -> notebook_r2_ternary/, notebook_r2_control/  (built locally; pushing = running)
"""
import json
import pprint
from pathlib import Path

HERE = Path(__file__).resolve().parent

ARMS = {
    # cache_rate_s: seconds per item per GPU, measured in round-2 launch 1 (ternary fp32 1.6; control fp16 ~0.4)
    "ternary": {"slug": "bitjudge-r2-ternary", "arm": "bitnet", "cap_hours": 6.5, "body_dtype": "fp32",
                "run_agree": False, "depths": [15, 23, 30], "cache_rate_s": 1.6},
    "control": {"slug": "bitjudge-r2-control", "arm": "qwen", "cap_hours": 5.0, "body_dtype": None,
                "run_agree": True, "depths": [14, 21, 28], "cache_rate_s": 0.45},
}
COMMON = {"seed": 0, "layer_epochs": 2, "conv_epochs": 6, "patience": 2, "lr": 2e-4, "batch": 8,
          "stageL_train_n": 2500, "disk_guard_gb": 55, "n_eval_items": 3412,   # addendum R2-A (disk quota)
          "agree_n": 50, "agree_min_cos": 0.995, "temps": [1, 2],
          # reserves from round-1 measurements: ~13.7 min per epoch over ~9.6K items on one T4 (v4 log)
          "epoch_min": 13.7, "gate_predict_min": 15, "pins": {"transformers": "5.18.0"}}


def cells(a):
    cfg = dict(COMMON, **{k: a[k] for k in ("arm", "cap_hours", "body_dtype", "run_agree", "depths", "cache_rate_s")})
    c0 = ("# ---- CFG (single source of truth; asserted) ----\n"
          f"CFG = {pprint.pformat(cfg, sort_dicts=False)}\n"
          "import time\nT0 = time.time()\n"
          "assert CFG['arm'] in ('bitnet', 'qwen') and CFG['temps'] == [1, 2] and CFG['layer_epochs'] == 2\n"
          "assert CFG['conv_epochs'] == 6 and CFG['patience'] == 2 and CFG['lr'] == 2e-4 and CFG['seed'] == 0\n"
          "assert (CFG['arm'] == 'bitnet') == (CFG['body_dtype'] == 'fp32' and not CFG['run_agree'])\n"
          "assert CFG['stageL_train_n'] == 2500 and CFG['disk_guard_gb'] == 55\n"
          "print('CFG ok', CFG['arm'])")
    c1 = """# ---- env (fail fast) ----
import os, sys, json, shutil, subprocess
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
DATA = next((d for d, _, f in os.walk("/kaggle/input") if "r2_run.py" in f), None)
assert DATA, list(os.walk("/kaggle/input"))[:5]
for f in ["st_train.jsonl", "st_val.jsonl", "st_eval_rt.jsonl", "st_eval_gb.jsonl", "st_eval_platt.jsonl",
          "gold_rt_val.json", "r2_run.py", "r2_student.py", "joint_schema_model.py"]:
    assert os.path.exists(f"{DATA}/{f}"), f"missing {f}"
n = {f: sum(1 for _ in open(f"{DATA}/{f}")) for f in ["st_train.jsonl", "st_val.jsonl", "st_eval_rt.jsonl", "st_eval_gb.jsonl", "st_eval_platt.jsonl"]}
print(n); assert n == {"st_train.jsonl": 9998, "st_val.jsonl": 493, "st_eval_rt.jsonl": 2700, "st_eval_gb.jsonl": 412, "st_eval_platt.jsonl": 300}
os.makedirs("/kaggle/tmp", exist_ok=True)
free = shutil.disk_usage("/kaggle/tmp").free / 1e9; print("free /kaggle/tmp GB", round(free)); assert free > 300
"""
    c2 = """# ---- deps ----
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CFG['pins']['transformers']}", "accelerate>=1.10"],
                   capture_output=True, text=True); print(r.stderr[-1500:])
import torch, transformers
assert transformers.__version__ == CFG["pins"]["transformers"] and torch.cuda.device_count() == 2
print("torch", torch.__version__, "transformers", transformers.__version__)
"""
    c3 = """# ---- staged run on both GPUs (FOLLOWUP_BRIEF §3, §6 + addendum R2-A: two-phase fp8 cache) ----
import json as _j
OUT = "/kaggle/working/r2"
DEADLINE = T0 + CFG["cap_hours"] * 3600
cfg = {k: CFG[k] for k in ("arm", "seed", "layer_epochs", "conv_epochs", "patience", "lr", "batch", "agree_n",
                           "agree_min_cos", "stageL_train_n", "disk_guard_gb")}
cfg.update(data=DATA, out=OUT, cache="/kaggle/tmp/r2cache", body_dtype=CFG["body_dtype"] or "fp32",
           deadline_ts=DEADLINE - 60 * CFG["gate_predict_min"])
os.makedirs(OUT, exist_ok=True)
def run(*args, wait=True):
    p = subprocess.Popen([sys.executable, f"{DATA}/r2_run.py", *args], cwd=DATA)
    if wait:
        assert p.wait() == 0, f"stage {args[0]} failed"
    return p
def du_gb():
    return sum(f.stat().st_size for f in __import__("pathlib").Path(cfg["cache"]).rglob("*.npy")) / 1e9
# 1) body dtype (control arm: agreement rule; ternary arm: fixed fp32, measured in round 1)
if CFG["run_agree"]:
    run("agree", _j.dumps(cfg))
    ag = _j.load(open(f"{OUT}/agreement.json")); print(ag)
    cfg["body_dtype"] = "fp16" if ag["use_fp16"] else "fp32"
print("body dtype:", cfg["body_dtype"], flush=True)
E = CFG["epoch_min"]
EL = E * CFG["stageL_train_n"] / 9600          # Stage L epochs run on the 2,500-item subsample
# 2) Phase A cache: val + Stage-L train subsample at all depths (no deadline: small, fixed)
ps = [run("cache", _j.dumps(cfg), str(k), "2", f"cuda:{k}", str(DEADLINE), "A", wait=False) for k in (0, 1)]
assert all(p.wait() == 0 for p in ps), "cache A failed"
print(f"phase A done at +{(time.time() - T0) / 60:.0f} min; cache {du_gb():.1f} GB", flush=True)
# 3) Stage L (rule 1 if the remaining plan cannot fit)
phaseB_min = (CFG["n_eval_items"] + 9998 - CFG["stageL_train_n"]) / 2 * CFG["cache_rate_s"] / 60
left_min = (DEADLINE - time.time()) / 60 - CFG["gate_predict_min"]
depths = list(CFG["depths"])
if left_min < 2 * CFG["layer_epochs"] * EL + phaseB_min + CFG["conv_epochs"] * E:
    depths = depths[1:]
    print("RULE 1 applied: Stage L depths", depths, flush=True)
if len(depths) == 3:
    ps = [run("layer", _j.dumps(cfg), f"{depths[0]},{depths[2]}", "cuda:0", wait=False),
          run("layer", _j.dumps(cfg), f"{depths[1]}", "cuda:1", wait=False)]
else:
    ps = [run("layer", _j.dumps(cfg), f"{depths[0]}", "cuda:0", wait=False),
          run("layer", _j.dumps(cfg), f"{depths[1]}", "cuda:1", wait=False)]
assert all(p.wait() == 0 for p in ps), "Stage L failed"
run("select_layer", _j.dumps(cfg))
run("prune", _j.dumps(cfg))
# 4) Phase B cache: eval sets + remaining train at the selected depth (deadline + disk guard bound train)
cache_end = DEADLINE - 60 * (CFG["gate_predict_min"] + CFG["conv_epochs"] * E)
print(f"phase B: cache until +{(cache_end - T0) / 60:.0f} min of {CFG['cap_hours'] * 60:.0f}", flush=True)
ps = [run("cache", _j.dumps(cfg), str(k), "2", f"cuda:{k}", str(cache_end), "B", wait=False) for k in (0, 1)]
assert all(p.wait() == 0 for p in ps), "cache B failed"
for k in (0, 1):
    for ph in ("A", "B"):
        s_ = _j.load(open(f"{OUT}/cache_{ph}_shard{k}.json")); print(ph, k, s_["stats"], s_["written_gb"], "GB")
print(f"cache total {du_gb():.1f} GB at +{(time.time() - T0) / 60:.0f} min", flush=True)
# 5) Stage C (rule 2: cap at 5 epochs if the remaining time cannot fit 6)
left_min = (DEADLINE - time.time()) / 60 - CFG["gate_predict_min"]
if left_min < CFG["conv_epochs"] * E:
    cfg["conv_epochs"] = 5
    print("RULE 2 applied: Stage C max epochs 5", flush=True)
ps = [run("conv", _j.dumps(cfg), "1", "cuda:0", wait=False), run("conv", _j.dumps(cfg), "2", "cuda:1", wait=False)]
assert all(p.wait() == 0 for p in ps), "Stage C failed"
# 6) gate BEFORE any test prediction, then predict
run("gate", _j.dumps(cfg), "cuda:0")
print(open(f"{OUT}/gate.json").read())
run("predict", _j.dumps(cfg), "cuda:0")
print(open(f"{OUT}/selection.json").read())
print(f"R2 {CFG['arm']} wall {(time.time() - T0) / 60:.1f} min")
"""
    return [c0, c1, c2, c3]


def main():
    for name, a in ARMS.items():
        out = HERE / f"notebook_r2_{name}"
        out.mkdir(parents=True, exist_ok=True)
        nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                         "source": c.splitlines(keepends=True)} for c in cells(a)],
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                           "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        (out / f"{a['slug'].replace('-', '_')}.ipynb").write_text(json.dumps(nb, indent=1))
        (out / "kernel-metadata.json").write_text(json.dumps({
            "id": f"shubhamsuneja/{a['slug']}", "title": a["slug"], "code_file": f"{a['slug'].replace('-', '_')}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": ["shubhamsuneja/bitjudge-r2-data"],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
        print("wrote", out)


if __name__ == "__main__":
    main()
