#!/usr/bin/env bash
# CPU end-to-end smoke of one round-2 arm on tiny slices: every stage, in launch order.
# Usage: r2_smoke.sh <arm: bitnet|qwen> <workdir>
set -euo pipefail
ARM=$1; W=$2
D=/root/.openclaw/workspace/bitjudge/kaggle/r2_dataset
P=/opt/clef-venv/bin/python
mkdir -p "$W"
DL=$(( $(date +%s) + 7200 ))
CFG=$(printf '{"data":"%s","out":"%s/out","cache":"%s/cache","arm":"%s","seed":0,"deadline_ts":%s,"layer_epochs":1,"conv_epochs":2,"patience":1,"lr":0.0003,"batch":4,"body_dtype":"fp32","agree_n":2,"agree_min_cos":0.995,"agree_devices":["cpu","cpu"],"limit":8,"stageL_train_n":4,"disk_guard_gb":55}' "$D" "$W" "$W" "$ARM" "$DL")
cd "$D"
f() { grep -v -i -E "warn|Loading weights|GPU available|torch_dtype|detach" || true; }
$P r2_run.py agree "$CFG" 2>&1 | f
$P r2_run.py cache "$CFG" 0 2 cpu $DL A 2>&1 | f
$P r2_run.py cache "$CFG" 1 2 cpu $DL A 2>&1 | f
case $ARM in bitnet) DE="15,23,30" ;; qwen) DE="14,21,28" ;; esac
$P r2_run.py layer "$CFG" "$DE" cpu 2>&1 | f
$P r2_run.py select_layer "$CFG" 2>&1 | f
$P r2_run.py prune "$CFG" 2>&1 | f
$P r2_run.py cache "$CFG" 0 2 cpu $DL B 2>&1 | f
$P r2_run.py cache "$CFG" 1 2 cpu $DL B 2>&1 | f
find "$W/cache" -name "*.npy" | awk -F/ '{print $(NF-2)"/"$(NF-1)}' | sort | uniq -c
$P r2_run.py conv "$CFG" 1,2 cpu 2>&1 | f
$P r2_run.py gate "$CFG" cpu 2>&1 | f
$P r2_run.py predict "$CFG" cpu 2>&1 | f
ls "$W/out" "$W/out/all_T"; wc -l "$W"/out/student_*.jsonl
echo "SMOKE OK $ARM"
