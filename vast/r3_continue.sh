#!/usr/bin/env bash
# Runs ON the vast.ai instance AFTER r3_job.sh has finished (amendment R3-C). Usage: bash r3_continue.sh <arm>
# Continues every cap_bound seed of <arm> uncapped (plateau + 1 h only), then recomputes gate + predictions.
# Everything the arm wrote at the cap is preserved under out/<arm>_capbound/. Writes STATUS (RUNNING|DONE|FAILED:<why>)
# and CONT_DONE_<arm> on success.
set -uo pipefail
ARM=$1
W=/workspace/r3
echo RUNNING > $W/STATUS
trap 'echo "FAILED:continue line $LINENO" > $W/STATUS' ERR
set -e
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 TORCHDYNAMO_DISABLE=1
R=$W/code/r3_run.py
CFG=$(grep "^== $ARM .* cfg " $W/logs/job.log | head -1 | sed 's/.* cfg //')
[ -f $W/NO_CAP ] || { echo "FAILED:NO_CAP flag missing" > $W/STATUS; exit 1; }
echo "== $ARM continuation $(date -u +%FT%TZ) cfg $CFG" | tee -a $W/logs/job.log
mkdir -p $W/out/${ARM}_capbound
cp -a $W/out/$ARM/. $W/out/${ARM}_capbound/          # snapshot of the capped state (gate, preds, train json, ckpts)
python $W/code/r3_continue.py $W/out/$ARM 0 1 2>&1 | tee -a $W/logs/${ARM}_continue.log
PIDS=""
for S in 0 1; do
  ( python $R train "$CFG" $S > $W/logs/${ARM}_seed${S}_cont.log 2>&1 ) & PIDS="$PIDS $!"
done
for P in $PIDS; do wait $P; done
python $R gate "$CFG" 2>&1 | tee $W/logs/${ARM}_gate_cont.log
python $R predict "$CFG" 2>&1 | tee $W/logs/${ARM}_predict_cont.log
echo "== $ARM continuation finished $(date -u +%FT%TZ)" | tee -a $W/logs/job.log
touch $W/CONT_DONE_$ARM
echo DONE > $W/STATUS
