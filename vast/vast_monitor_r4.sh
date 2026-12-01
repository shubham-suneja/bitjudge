#!/usr/bin/env bash
# Uncapped watchdog for one round-4 vast instance (standing rule R3-C: cost is monitoring-only, never auto-kill).
# Every 5 min: pull outputs/logs/STATUS home (no checkpoints) and log elapsed time + cost; every ~30 min: background pull
# of the checkpoints (*.pt, 1.3 GB each). On STATUS DONE or FAILED: wait for any checkpoint pull, final pull, then DESTROY
# the instance and verify it is gone. Never destroys a RUNNING job. If the host stops answering, it keeps trying and
# logs it (no kill); the operator-side remedy is a resume from the pulled checkpoints (ROUND4_BRIEF §5).
# Teardown is PER INSTANCE (Shubham 2026-10-09 18:43 CEST): the moment THIS instance's job reports DONE/FAILED, its
# outputs are pulled, verified by verify_r4_pull.py (every remote file present locally with equal size + sha256; DONE:
# all prediction files complete and sane), and only then is THIS instance destroyed. Nothing waits on other instances.
# An unverified pull is retried forever; it never falls through to destroy. Nothing local is ever deleted.
# Usage: vast_monitor_r4.sh <instance_id> <run_dir> <dollars_per_hour> <created_epoch_s>
set -uo pipefail
IID=$1; RUN=$2; DPH=$3; T0=$4
LOG=$RUN/driver.log
log() { echo "$(date -u +%H:%M:%SZ) [monitor] $*" | tee -a $LOG; }
URL=$(vastai ssh-url $IID 2>/dev/null); HOSTPORT=${URL#ssh://}; H=${HOSTPORT%:*}; PORT=${HOSTPORT##*:}
SSHOPT="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o ServerAliveInterval=30 -o LogLevel=ERROR"
W=/workspace/r4
# rsync exit 24 = "some files vanished" (a checkpoint renamed mid-transfer by the atomic save): a successful pull
pull() { rsync -az -e "ssh $SSHOPT -p $PORT" --exclude 'cache' --exclude '*.pt' --exclude '*.tmp' $H:$W/out $H:$W/logs $H:$W/STATUS $H:$W/logs_job.out $RUN/ 2>>$LOG; local rc=$?; [ $rc -eq 0 ] || [ $rc -eq 24 ]; }
pull_best() { rsync -az -e "ssh $SSHOPT -p $PORT" --include '*/' --include 'best_seed*.pt' --exclude '*' $H:$W/out $RUN/ 2>>$LOG; }
SEEDS=$(basename $RUN | sed -E 's/.*_s([0-9]+)-([0-9]+)$/\1 \2/')
pull_ckpt() { rsync -az -e "ssh $SSHOPT -p $PORT" --include '*/' --include '*.pt' --exclude '*' $H:$W/out $RUN/ 2>>$LOG; }
CKPID=""; IT=0; FAILS=0
log "uncapped r4 monitor started for instance $IID ($H:$PORT)"
while true; do
  if pull; then FAILS=0; else FAILS=$((FAILS + 1)); log "pull failed ($FAILS in a row) — host unreachable? not killing anything"; fi
  S=$(cat $RUN/STATUS 2>/dev/null || echo UNKNOWN)
  EL=$(( ($(date +%s) - T0) / 60 ))
  log "status $S  elapsed ${EL} min  cost ~\$$(python3 -c "print(round($DPH * $EL / 60, 2))")"
  case "$S" in DONE|FAILED*) break ;; esac
  IT=$((IT + 1))
  if [ $((IT % 6)) -eq 1 ] && { [ -z "$CKPID" ] || ! kill -0 $CKPID 2>/dev/null; }; then
    pull_ckpt & CKPID=$!; log "checkpoint pull started (bg pid $CKPID)"
  fi
  sleep 300
done
# --- per-instance teardown: final pull -> verify -> destroy (never destroy unverified) ---
case "$S" in DONE) MODE=done ;; *) MODE=failed ;; esac
if [ "$MODE" = done ] && [ -n "$CKPID" ] && kill -0 $CKPID 2>/dev/null; then
  pkill -P $CKPID 2>/dev/null; kill $CKPID 2>/dev/null; log "stopped the periodic checkpoint pull (training state not needed after DONE)"
elif [ -n "$CKPID" ]; then
  wait $CKPID 2>/dev/null
fi
TRY=0
while true; do
  TRY=$((TRY + 1))
  pull
  if [ "$MODE" = done ]; then pull_best; else pull_ckpt; fi
  if python3 $(dirname $0)/verify_r4_pull.py $RUN $H $PORT $SEEDS $MODE >> $LOG 2>&1; then
    log "final pull VERIFIED (attempt $TRY, mode $MODE) -> $RUN (status $(cat $RUN/STATUS))"; break
  fi
  log "final pull NOT verified (attempt $TRY) — instance kept, retrying (see verify output above)"
  sleep $([ $TRY -lt 10 ] && echo 60 || echo 300)
done
log "DESTROYING instance $IID"
for i in 1 2 3 4 5; do vastai destroy instance $IID >> $LOG 2>&1 && break; sleep 10; done
sleep 5
if vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; sys.exit(0 if $IID in [i['id'] for i in json.load(sys.stdin)] else 1)"; then
  log "WARNING: $IID still listed — retrying destroy"; vastai destroy instance $IID >> $LOG 2>&1; sleep 5
  vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; sys.exit(0 if $IID in [i['id'] for i in json.load(sys.stdin)] else 1)" \
    && log "ERROR: $IID STILL listed after retry — needs manual destroy" || log "instance $IID destroyed on retry (not listed)"
else
  log "instance $IID destroyed (not listed)"
fi
