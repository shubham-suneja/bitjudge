#!/usr/bin/env bash
# After BOTH round-2 kernels are COMPLETE: fetch outputs, then run the pre-registered evaluation.
set -euo pipefail
B=/root/.openclaw/workspace/bitjudge
cd /root/.openclaw/workspace/kaggle-harness && . ./kenv.sh
for a in ternary control; do
  "$KAGGLE_BIN" kernels status shubhamsuneja/bitjudge-r2-$a
  mkdir -p $B/kaggle/out_r2_$a && "$KAGGLE_BIN" kernels output shubhamsuneja/bitjudge-r2-$a -p $B/kaggle/out_r2_$a
  cat $B/kaggle/out_r2_$a/r2/gate.json
done
cd $B && python3 eval_round2.py kaggle/out_r2_ternary/r2 kaggle/out_r2_control/r2
