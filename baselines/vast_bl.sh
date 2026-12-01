#!/usr/bin/env bash
# Local driver for the ONE baseline-study vast instance (baselines/PROTOCOL.md §9). Derived from vast/vast_r4.sh.
# Usage: vast_bl.sh real|ours   (ours = amendment A4: only run_ours_gpu.py, via bl_job_ours.sh)
# HARD RULES: on-demand; reliability > 0.99; nvidia-smi must show the 4090 before anything runs; outputs pulled every
# 5 min; any failure BEFORE the job is confirmed RUNNING destroys the instance (EXIT trap); after that only the monitor
# destroys, after a verified final pull (DONE / FAILED / cost stop at $14 of the $15 cap).
set -uo pipefail
MODE=${1:-real}
JOB=$([ "$MODE" = ours ] && echo bl_job_ours.sh || echo bl_job.sh)
B=/root/.openclaw/workspace/bitjudge
RUN=$B/baselines/runs/$(date -u +%Y%m%dT%H%M%SZ)_${MODE}; mkdir -p $RUN
LOG=$RUN/driver.log
log() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a $LOG; }
DISK=150
IID=""
destroy() {
  if [ -n "$IID" ]; then
    log "DESTROYING instance $IID (pre-handoff exit)"
    for i in 1 2 3 4 5; do vastai destroy instance $IID >> $LOG 2>&1 && break; sleep 10; done
    sleep 5
    if vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; sys.exit(0 if $IID in [i['id'] for i in json.load(sys.stdin)] else 1)"; then
      log "WARNING: instance $IID still listed after destroy — retrying"; vastai destroy instance $IID >> $LOG 2>&1
    else
      log "instance $IID destroyed (not listed)"
    fi
    IID=""
  fi
}
trap 'destroy' EXIT
trap 'log "interrupted before handoff"; exit 130' INT TERM

# 1) offer: on-demand 4090, reliability > 0.99, cheapest first; skip offers on machines this round already uses
USED="16346"   # A7: machine 16346 went offline during run 3
OFFERS=$(vastai search offers "gpu_name=RTX_4090 num_gpus=1 reliability>0.99 disk_space>=$DISK cpu_ram>=48 inet_down>=500 cuda_vers>=12.8 rentable=true verified=true" \
        -d --storage $DISK -o dph_total --limit 20 --raw | python3 -c "
import json,sys; used=set('$USED'.split(','))
for x in [x for x in json.load(sys.stdin) if str(x.get('machine_id')) not in used][:5]:
    print(x['id'], x['dph_total'], x.get('reliability2', x.get('reliability')), x.get('machine_id'))")
# 2) create (on-demand; SSH; direct); offers can vanish between search and create (no_such_ask) -> next cheapest
while read OID DPH REL MID; do
  [ -n "$OID" ] || continue
  log "offer $OID  machine $MID  \$/h $DPH  reliability $REL  disk $DISK GB  mode $MODE"
  python3 -c "assert float('$REL') > 0.99, 'reliability <= 0.99'" || continue
  CREATE=$(vastai create instance $OID --image pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime --disk $DISK --ssh --direct --cancel-unavail \
        --label bitjudge-baselines-$MODE --raw 2>&1)
  IID=$(echo "$CREATE" | python3 -c "import json,sys; print(json.load(sys.stdin)['new_contract'])" 2>/dev/null)
  [ -n "$IID" ] && break
  log "create failed: $(echo "$CREATE" | grep -v -i api_key | head -2) — trying next offer"
done <<< "$OFFERS"
[ -n "$IID" ] || { log "no offer could be created"; exit 1; }
log "created instance $IID"
echo "$IID $DPH" > $RUN/instance.txt
T0=$(date +%s)

# 3) wait for running + SSH
ST=""
for i in $(seq 1 60); do
  ST=$(vastai show instance $IID --raw 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))" 2>/dev/null)
  [ "$ST" = running ] && break; sleep 20
done
[ "$ST" = running ] || { log "instance never reached running (status $ST)"; exit 1; }
URL=$(vastai ssh-url $IID 2>/dev/null); HOSTPORT=${URL#ssh://}; H=${HOSTPORT%:*}; PORT=${HOSTPORT##*:}
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o ServerAliveInterval=30 -o LogLevel=ERROR -p $PORT $H"
OK=""; for i in $(seq 1 30); do $SSH true 2>/dev/null && { OK=1; break; }; sleep 10; done
[ -n "$OK" ] || { log "ssh never came up"; exit 1; }
log "ssh $H:$PORT ready after $(( ($(date +%s) - T0) / 60 )) min"

# 4) verify GPU BEFORE starting anything (rule)
$SSH nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>&1 | tee -a $LOG | grep -q 4090 \
  || { log "nvidia-smi does not show a 4090 — aborting"; exit 1; }

# 5) ship code + data + items, start the job detached, confirm RUNNING
RS="rsync -az -e \"ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p $PORT\""
$SSH "mkdir -p /workspace/bl/code /workspace/bl/data /workspace/bl/items" || exit 1
eval $RS $B/baselines/{run_baseline.py,prompt.py,run_minicheck.py,run_ours_gpu.py,check_rows.py,weights_sha256.json,$JOB} $B/student/r3_student.py $H:/workspace/bl/code/ || exit 1
eval $RS $B/kaggle/r4_dataset/joint_schema_model.py $B/kaggle/r4_dataset/st_eval_rt.jsonl $B/vast/runs/r4_20261009T141341Z_real_s6-7/out/bitnet/best_seed6.pt $H:/workspace/bl/data/ || exit 1
eval $RS $B/baselines/{subset,platt,smoke}.jsonl $H:/workspace/bl/items/ || exit 1
$SSH "cd /workspace/bl && sha256sum code/* data/* items/*" > $RUN/shipped.sha256 2>>$LOG
( cd $B && sha256sum baselines/{run_baseline.py,prompt.py,run_minicheck.py,run_ours_gpu.py,check_rows.py,weights_sha256.json,$JOB,subset.jsonl,platt.jsonl,smoke.jsonl} student/r3_student.py kaggle/r4_dataset/joint_schema_model.py kaggle/r4_dataset/st_eval_rt.jsonl vast/runs/r4_20261009T141341Z_real_s6-7/out/bitnet/best_seed6.pt ) > $RUN/local.sha256
python3 - $RUN <<'PY' || { log "shipped files differ from local"; exit 1; }
import sys
from pathlib import Path
run = Path(sys.argv[1])
rem = {l.split()[1].split('/')[-1]: l.split()[0] for l in open(run / 'shipped.sha256')}
loc = {l.split()[1].split('/')[-1]: l.split()[0] for l in open(run / 'local.sha256')}
bad = [k for k in loc if rem.get(k) != loc[k]]
assert not bad, bad
print('shipped == local for', len(loc), 'files')
PY
$SSH -f "cd /workspace/bl && setsid nohup bash code/$JOB > logs_job.out 2>&1 < /dev/null &"
sleep 30
$SSH "cat /workspace/bl/STATUS" 2>/dev/null | grep -q RUNNING || { log "remote job not RUNNING after 30 s"; exit 1; }
log "job started (detached) — handing over to the monitor"

# 6) handoff: from here only the monitor may destroy (after the verified final pull)
trap - EXIT INT TERM
exec $B/baselines/$([ "$MODE" = ours ] && echo vast_monitor_bl_v2.sh || echo vast_monitor_bl.sh) $IID $RUN $DPH $T0
