#!/usr/bin/env bash
# Local driver for ONE round-4 vast instance (ROUND4_BRIEF.md §5). Usage: vast_r4.sh <smoke|real> <data_dir> "<seedA> <seedB>"
# HARD RULES (Shubham): on-demand only; reliability > 0.99; nvidia-smi must show the 4090 before anything runs;
# checkpoints every 5 min on the instance; outputs pulled home every 5 min, checkpoints every ~30 min.
# Destroy discipline: any failure BEFORE the job is confirmed RUNNING destroys the instance (EXIT trap). Once RUNNING,
# the driver hands over to vast_monitor_r4.sh, which destroys only after the final pull on DONE/FAILED (no wall caps,
# standing rule R3-C: cost is monitoring-only, nothing kills a running job).
set -uo pipefail
MODE=$1; DATA=$2; SEEDS=$3
B=/root/.openclaw/workspace/bitjudge
TAG=$(echo $SEEDS | tr ' ' '-')
RUN=$B/vast/runs/r4_$(date -u +%Y%m%dT%H%M%SZ)_${MODE}_s$TAG; mkdir -p $RUN
LOG=$RUN/driver.log
log() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a $LOG; }
if [ "$MODE" = smoke ]; then DISK=60; else DISK=160; fi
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
USED=$(vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; print(','.join(str(i.get('machine_id')) for i in json.load(sys.stdin)))")
OFFERS=$(vastai search offers "gpu_name=RTX_4090 num_gpus=1 reliability>0.99 disk_space>=$DISK cpu_ram>=48 inet_down>=500 cuda_vers>=12.4 rentable=true verified=true" \
        -d --storage $DISK -o dph_total --limit 20 --raw | python3 -c "
import json,sys; used=set('$USED'.split(','))
for x in [x for x in json.load(sys.stdin) if str(x.get('machine_id')) not in used][:5]:
    print(x['id'], x['dph_total'], x.get('reliability2', x.get('reliability')), x.get('machine_id'))")
# 2) create (on-demand; SSH; direct); offers can vanish between search and create (no_such_ask) -> next cheapest
while read OID DPH REL MID; do
  [ -n "$OID" ] || continue
  log "offer $OID  machine $MID  \$/h $DPH  reliability $REL  disk $DISK GB  mode $MODE  seeds $SEEDS  (no wall cap)"
  python3 -c "assert float('$REL') > 0.99, 'reliability <= 0.99'" || continue
  CREATE=$(vastai create instance $OID --image pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime --disk $DISK --ssh --direct --cancel-unavail \
        --label bitjudge-r4-$MODE-s$TAG --raw 2>&1)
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

# 5) ship code + data, start the job detached, confirm RUNNING
RS="rsync -az -e \"ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p $PORT\""
$SSH "mkdir -p /workspace/r4/code /workspace/r4/data" || exit 1
eval $RS $B/student/r4_run.py $B/student/r3_student.py $B/vast/r4_job.sh $H:/workspace/r4/code/ || exit 1
eval $RS --exclude '*.py' $DATA/ $H:/workspace/r4/data/ || exit 1
eval $RS $DATA/joint_schema_model.py $H:/workspace/r4/data/ || exit 1
$SSH -f "cd /workspace/r4 && SEEDS='$SEEDS' setsid nohup bash code/r4_job.sh $MODE > logs_job.out 2>&1 < /dev/null &"
sleep 30
$SSH "cat /workspace/r4/STATUS" 2>/dev/null | grep -q RUNNING || { log "remote job not RUNNING after 30 s"; exit 1; }
log "job started (detached) — handing over to the uncapped monitor"

# 6) handoff: from here only the monitor may destroy (after the final pull on DONE/FAILED)
trap - EXIT INT TERM
exec $B/vast/vast_monitor_r4.sh $IID $RUN $DPH $T0
