#!/usr/bin/env bash
# CPU end-to-end smoke of one round-3 arm on tiny slices: cache -> train seeds 0,1 (concurrent) incl. a KILL+RESUME of
# seed 0 mid-training -> gate -> predict. Usage: r3_smoke.sh <bitnet|qwen> <workdir> <data_dir>
set -uo pipefail
ARM=$1; W=$2; D=$3; P=/opt/clef-venv/bin/python
R=/root/.openclaw/workspace/bitjudge/student/r3_run.py
mkdir -p "$W"
DT=$([ "$ARM" = bitnet ] && echo fp32 || echo fp16)
DL=$(( $(date +%s) + 5400 ))
CFG=$(printf '{"data":"%s","out":"%s/out","cache":"%s/cache","arm":"%s","device":"cpu","body_dtype":"%s","K":10,"disk_guard_gb":60,"max_epochs":3,"patience":1,"lr":0.0002,"batch":4,"micro":2,"ckpt_min":0.02,"deadline_ts":%s,"reserve_min":1,"limit":10,"concurrency":2}' "$D" "$W" "$W" "$ARM" "$DT" "$DL")
f() { grep -v -i -E "warn|Loading weights|GPU available|torch_dtype" || true; }
set -e
$P $R cache "$CFG" 2>&1 | f
# seed 0: kill after its first checkpoint lands, then resume
( $P $R train "$CFG" 0 > "$W/seed0_first.log" 2>&1 ) & PID=$!
for i in $(seq 1 600); do [ -f "$W/out/ckpt_seed0.pt" ] && break; sleep 1; done
sleep 2; kill $PID 2>/dev/null || true; wait $PID 2>/dev/null || true
echo "seed0 killed after first checkpoint: $(ls "$W/out" | tr '\n' ' ')"
$P $R train "$CFG" 0 2>&1 | f &
$P $R train "$CFG" 1 2>&1 | f &
wait
$P $R gate "$CFG" 2>&1 | f
$P $R predict "$CFG" 2>&1 | f
cat "$W/out/budget.json"; echo; cat "$W/out/train_seed0.json" | head -c 400; echo
ls "$W/out" "$W/out/seed1"; wc -l "$W"/out/student_*.jsonl
echo "R3 SMOKE OK $ARM"
