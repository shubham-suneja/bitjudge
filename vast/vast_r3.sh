#!/usr/bin/env bash
# Local driver for round-3 training on vast.ai (FOLLOWUP_R3_BRIEF addendum R3-A). Usage: vast_r3.sh <smoke|real> <data_dir>
# HARD RULES (Shubham): on-demand only; reliability > 0.99; verify the GPU with nvidia-smi before running; checkpoints
# rsynced home every 5 min; the instance is DESTROYED on every exit path (success, failure, wall cap, Ctrl-C, kill).
set -uo pipefail
MODE=$1; DATA=$2; ARMS_ARG=${3:-"qwen bitnet"}
B=/root/.openclaw/workspace/bitjudge
RUN=$B/vast/runs/$(date -u +%Y%m%dT%H%M%SZ)_$MODE; mkdir -p $RUN
LOG=$RUN/driver.log
log() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a $LOG; }
if [ "$MODE" = smoke ]; then DISK=40; WALL_MIN=45; else DISK=160; WALL_MIN=480; fi   # real: 8 h hard cap (amendment R3-B)
IID=""
destroy() {
  if [ -n "$IID" ]; then
    log "DESTROYING instance $IID"
    for i in 1 2 3 4 5; do vastai destroy instance $IID >> $LOG 2>&1 && break; sleep 10; done
    sleep 5
    if vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; ids=[i['id'] for i in json.load(sys.stdin)]; sys.exit(0 if $IID in ids else 1)"; then
      log "WARNING: instance $IID still listed after destroy — retrying"; vastai destroy instance $IID >> $LOG 2>&1
    else
      log "instance $IID destroyed (not listed)"
    fi
    IID=""
  fi
}
trap 'destroy' EXIT
trap 'log "interrupted"; exit 130' INT TERM

# 1) offer: on-demand 4090, reliability > 0.99, enough disk/RAM/bandwidth, cheapest first
OFFER=$(vastai search offers "gpu_name=RTX_4090 num_gpus=1 reliability>0.99 disk_space>=$DISK cpu_ram>=48 inet_down>=500 cuda_vers>=12.4 rentable=true verified=true" \
        -d --storage $DISK -o dph_total --limit 5 --raw | python3 -c "import json,sys; o=json.load(sys.stdin); print(o[0]['id'], o[0]['dph_total'], o[0]['reliability2'] if 'reliability2' in o[0] else o[0].get('reliability'))")
read OID DPH REL <<< "$OFFER"
log "offer $OID  \$/h $DPH  reliability $REL  disk $DISK GB  mode $MODE  wall cap $WALL_MIN min"
python3 -c "assert float('$REL') > 0.99, 'reliability <= 0.99'"

# 2) create (on-demand; SSH; direct)
CREATE=$(vastai create instance $OID --image pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime --disk $DISK --ssh --direct --cancel-unavail \
      --label bitjudge-r3-$MODE --raw 2>&1)
IID=$(echo "$CREATE" | python3 -c "import json,sys; print(json.load(sys.stdin)['new_contract'])" 2>/dev/null)
[ -n "$IID" ] || { log "create failed: $(echo "$CREATE" | grep -v -i api_key | head -5)"; exit 1; }
log "created instance $IID"
T0=$(date +%s)

# 3) wait for running + SSH
for i in $(seq 1 60); do
  ST=$(vastai show instance $IID --raw 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))" 2>/dev/null)
  [ "$ST" = running ] && break; sleep 20
done
[ "$ST" = running ] || { log "instance never reached running (status $ST)"; exit 1; }
URL=$(vastai ssh-url $IID 2>/dev/null); HOSTPORT=${URL#ssh://}; H=${HOSTPORT%:*}; PORT=${HOSTPORT##*:}
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o ServerAliveInterval=30 -p $PORT $H"
for i in $(seq 1 30); do $SSH true 2>/dev/null && break; sleep 10; done
log "ssh $H:$PORT ready after $(( ($(date +%s) - T0) / 60 )) min"

# 4) verify GPU BEFORE starting anything (rule)
$SSH nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>&1 | tee -a $LOG | grep -q 4090 \
  || { log "nvidia-smi does not show a 4090 — aborting"; exit 1; }

# 5) ship code + data, start the job detached
RS="rsync -az -e \"ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p $PORT\""
$SSH "mkdir -p /workspace/r3/code /workspace/r3/data"
eval $RS $B/student/r3_run.py $B/student/r3_student.py $B/vast/r3_job.sh $H:/workspace/r3/code/
eval $RS --exclude '*.py' $DATA/ $H:/workspace/r3/data/
eval $RS $DATA/joint_schema_model.py $H:/workspace/r3/data/
$SSH -f "cd /workspace/r3 && ARMS='$ARMS_ARG' setsid nohup bash code/r3_job.sh $MODE > logs_job.out 2>&1 < /dev/null &"
sleep 30
$SSH "cat /workspace/r3/STATUS" 2>/dev/null | grep -q RUNNING || { log "remote job not RUNNING after 30 s"; exit 1; }
log "job started (detached; watchdog active)"

# 6) watchdog: pull outputs + checkpoints home every 5 min; stop on DONE/FAILED or wall cap
while true; do
  sleep 300
  eval $RS --exclude 'cache' $H:/workspace/r3/out $H:/workspace/r3/logs $H:/workspace/r3/STATUS $H:/workspace/r3/logs_job.out $RUN/ 2>>$LOG
  S=$(cat $RUN/STATUS 2>/dev/null || echo UNKNOWN)
  EL=$(( ($(date +%s) - T0) / 60 ))
  log "status $S  elapsed ${EL} min  cost ~\$$(python3 -c "print(round($DPH * $EL / 60, 2))")"
  case "$S" in DONE|FAILED*) break ;; esac
  if [ $EL -ge $WALL_MIN ]; then log "WALL CAP $WALL_MIN min reached"; break; fi
  if ! $SSH true 2>/dev/null; then log "ssh unreachable (host failure?) — results so far are home; aborting"; break; fi
done
eval $RS --exclude 'cache' $H:/workspace/r3/out $H:/workspace/r3/logs $H:/workspace/r3/STATUS $H:/workspace/r3/logs_job.out $RUN/ 2>>$LOG
log "final pull done -> $RUN  (status $(cat $RUN/STATUS 2>/dev/null))"
# EXIT trap destroys the instance
