#!/usr/bin/env bash
# Uncapped watchdog for an ALREADY RUNNING vast job (amendment R3-C, 2026-10-09 06:18 CEST: no wall caps; stop only on
# plateau + 1 h). Every 5 min: pull outputs/logs/STATUS home and log elapsed time + cost (monitoring only, no auto-kill).
# On STATUS DONE: if any control (qwen) seed stopped with stop_reason=cap_bound (its in-memory 3 h deadline predated R3-C)
# and it has not been continued yet, launch vast/r3_continue.sh qwen on the instance (operator decision, option (a)) and
# keep monitoring. Otherwise (and on FAILED): final pull, then DESTROY the instance and verify. Never destroys a RUNNING job.
# Usage: vast_monitor.sh <instance_id> <run_dir> <dollars_per_hour> <created_epoch_s>
set -uo pipefail
IID=$1; RUN=$2; DPH=$3; T0=$4
LOG=$RUN/driver.log
log() { echo "$(date -u +%H:%M:%SZ) [monitor] $*" | tee -a $LOG; }
URL=$(vastai ssh-url $IID 2>/dev/null); HOSTPORT=${URL#ssh://}; H=${HOSTPORT%:*}; PORT=${HOSTPORT##*:}
SSHOPT="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o ServerAliveInterval=30 -o LogLevel=ERROR"
# fast pull (every 5 min): everything except checkpoints. ckpt pull (every ~30 min, background): the *.pt files
# (1.3 GB each; a full pull takes ~10-15 min on this link so it must not block the status loop).
pull() { rsync -az -e "ssh $SSHOPT -p $PORT" --exclude 'cache' --exclude '*.pt' $H:/workspace/r3/out $H:/workspace/r3/logs $H:/workspace/r3/STATUS $H:/workspace/r3/logs_job.out $RUN/ 2>>$LOG; }
pull_ckpt() { rsync -az -e "ssh $SSHOPT -p $PORT" --include '*/' --include '*.pt' --exclude '*' $H:/workspace/r3/out $RUN/ 2>>$LOG; }
needs_cont() {   # prints "yes" if a qwen seed is cap_bound and the continuation has not run yet
  ssh $SSHOPT -p $PORT $H "! test -e /workspace/r3/CONT_DONE_qwen && grep -q '\"stop_reason\": \"cap_bound\"' /workspace/r3/out/qwen/train_seed*.json 2>/dev/null && echo yes" 2>>$LOG
}
CKPID=""; IT=0; NLAUNCH=0
log "uncapped monitor v3 (with control continuation) started for instance $IID ($H:$PORT)"
while true; do
  pull
  S=$(cat $RUN/STATUS 2>/dev/null || echo UNKNOWN)
  EL=$(( ($(date +%s) - T0) / 60 ))
  log "status $S  elapsed ${EL} min  cost ~\$$(python3 -c "print(round($DPH * $EL / 60, 2))")"
  case "$S" in
    FAILED*) break ;;
    DONE)
      if [ "$(needs_cont)" = yes ] && [ $NLAUNCH -lt 3 ]; then
        NLAUNCH=$((NLAUNCH + 1))
        log "control arm has a cap_bound seed -> launching uncapped continuation (R3-C, option a)"
        ssh $SSHOPT -p $PORT -f $H "cd /workspace/r3 && setsid nohup bash code/r3_continue.sh qwen > logs/continue_job.out 2>&1 < /dev/null &" 2>>$LOG
        sleep 20
        log "continuation STATUS now: $(ssh $SSHOPT -p $PORT $H cat /workspace/r3/STATUS 2>>$LOG)"
        echo RUNNING > $RUN/STATUS
      else
        [ $NLAUNCH -ge 3 ] && log "WARNING: continuation did not start after 3 attempts — finishing with the capped control"
        break
      fi ;;
  esac
  IT=$((IT + 1))
  if [ $((IT % 6)) -eq 1 ] && { [ -z "$CKPID" ] || ! kill -0 $CKPID 2>/dev/null; }; then
    pull_ckpt & CKPID=$!; log "checkpoint pull started (bg pid $CKPID)"
  fi
  sleep 300
done
[ -n "$CKPID" ] && wait $CKPID 2>/dev/null
pull; pull_ckpt
log "final pull done -> $RUN (status $(cat $RUN/STATUS))"
log "DESTROYING instance $IID"
for i in 1 2 3 4 5; do vastai destroy instance $IID >> $LOG 2>&1 && break; sleep 10; done
sleep 5
if vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; sys.exit(0 if $IID in [i['id'] for i in json.load(sys.stdin)] else 1)"; then
  log "WARNING: $IID still listed — retrying destroy"; vastai destroy instance $IID >> $LOG 2>&1
else
  log "instance $IID destroyed (not listed)"
fi
