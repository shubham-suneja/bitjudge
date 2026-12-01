#!/usr/bin/env bash
# Round-3 automatic pipeline (operator-approved 2026-10-08): Kaggle labels -> r3 dataset -> vast real run -> eval.
# The vast driver (vast_r3.sh) destroys its instance on every exit path, after the final pull.
set -uo pipefail
B=/root/.openclaw/workspace/bitjudge
L=$B/vast/r3_pipeline.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
cd /root/.openclaw/workspace/kaggle-harness && . ./kenv.sh
for r in a b; do
  until "$KAGGLE_BIN" kernels status shubhamsuneja/bitjudge-label-r3$r 2>&1 | grep -q -E "COMPLETE|ERROR|CANCEL"; do sleep 120; done
  log "label-r3$r: $("$KAGGLE_BIN" kernels status shubhamsuneja/bitjudge-label-r3$r 2>&1)"
  mkdir -p $B/kaggle/out_label_r3$r && "$KAGGLE_BIN" kernels output shubhamsuneja/bitjudge-label-r3$r -p $B/kaggle/out_label_r3$r >> $L 2>&1
  log "label-r3$r rows: $(wc -l < $B/kaggle/out_label_r3$r/t27_resp2$r.jsonl 2>/dev/null || echo 0)"
done
cd $B
/opt/clef-venv/bin/python student/build_r3_data.py kaggle/out_label_r3a kaggle/out_label_r3b kaggle/r3_dataset >> $L 2>&1 || { log "BUILD FAILED"; exit 1; }
NEW=$(python3 -c "import json; print(json.load(open('kaggle/r3_dataset/r3_data_meta.json'))['n_new_di'])")
log "r3 dataset built: $(cat kaggle/r3_dataset/r3_data_meta.json | tr -d '\n ')"
if [ "$NEW" -lt 4000 ]; then log "GUARD: only $NEW new labels (< 4000) — NOT launching vast; needs a decision"; exit 2; fi
(date -u +"r3 dataset frozen %Y-%m-%dT%H:%M:%SZ before vast real run"; sha256sum kaggle/r3_dataset/st_train.jsonl student/r3_run.py student/r3_student.py vast/r3_job.sh vast/vast_r3.sh) >> groundbench/PREREG.sha256
log "launching vast real run"
vast/vast_r3.sh real kaggle/r3_dataset "qwen bitnet" >> $L 2>&1
RUN=$(ls -td vast/runs/*_real | head -1)
log "vast driver finished: run $RUN status $(cat $RUN/STATUS 2>/dev/null); instances listed now: $(vastai show instances --raw | python3 -c 'import json,sys; print(len(json.load(sys.stdin)))')"
[ "$(cat $RUN/STATUS 2>/dev/null)" = DONE ] || { log "real run not DONE — see $RUN"; exit 3; }
python3 eval_round2.py $RUN/out/bitnet $RUN/out/qwen results/round3_metrics.json >> $L 2>&1
log "EVAL DONE -> results/round3_metrics.json"
tail -4 $L
