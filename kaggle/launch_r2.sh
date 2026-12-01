#!/usr/bin/env bash
# Round-2 launch (FOLLOWUP_BRIEF.md). RUN ONLY AFTER: Kaggle quota reset (Sat 2026-10-10) + operator trigger.
# Pushing a kernel = running it. Both arms run concurrently (Kaggle allows 2 batch GPU sessions).
set -euo pipefail
B=/root/.openclaw/workspace/bitjudge
cd /root/.openclaw/workspace/kaggle-harness && . ./kenv.sh
"$KAGGLE_BIN" datasets status shubhamsuneja/bitjudge-r2-data | grep -qi ready || { echo "dataset not ready"; exit 1; }
for k in bitjudge-label-di bitjudge-label-clef bitjudge-lanea; do   # no stale sessions occupying the 2 slots
  s=$("$KAGGLE_BIN" kernels status shubhamsuneja/$k 2>&1 || true); echo "$k: $s"
  echo "$s" | grep -q RUNNING && { echo "a session is still RUNNING; aborting"; exit 1; }
done
"$KAGGLE_BIN" kernels push -p $B/kaggle/notebook_r2_ternary
"$KAGGLE_BIN" kernels push -p $B/kaggle/notebook_r2_control
sleep 30
for a in ternary control; do
  nohup "$KAGGLE_BIN" kernels logs -f shubhamsuneja/bitjudge-r2-$a > $B/kaggle/live_r2_$a.log 2>&1 &
  "$KAGGLE_BIN" kernels status shubhamsuneja/bitjudge-r2-$a
done
date -u +"launched %Y-%m-%dT%H:%M:%SZ" | tee -a $B/kaggle/r2_launch.log
