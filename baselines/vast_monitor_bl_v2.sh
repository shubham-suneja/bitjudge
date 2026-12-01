#!/usr/bin/env bash
# Watchdog for the baseline-study vast instance (PROTOCOL.md §9). Derived from vast/vast_monitor_r4.sh.
# Every 5 min: pull out/, logs/, STATUS home; log elapsed time + cost. Terminal states: DONE, FAILED*, or COST STOP
# (running cost >= $14 of Shubham's $15 hard cap -> kill the remote job, mark STATUS FAILED_COSTCAP).
# Teardown: final pull -> verify_bl_pull.py (sha256 manifest; DONE: completeness) -> destroy -> verify not listed.
# An unverified pull is retried; it never falls through to destroy, EXCEPT that at >= $15 it destroys after pulling
# what it can (hard cap) and logs the verification failure. Nothing local is ever deleted.
# Usage: vast_monitor_bl.sh <instance_id> <run_dir> <dollars_per_hour> <created_epoch_s>
set -uo pipefail
IID=$1; RUN=$2; DPH=$3; T0=$4
LOG=$RUN/driver.log
log() { echo "$(date -u +%H:%M:%SZ) [monitor] $*" | tee -a $LOG; }
URL=$(vastai ssh-url $IID 2>/dev/null); HOSTPORT=${URL#ssh://}; H=${HOSTPORT%:*}; PORT=${HOSTPORT##*:}
SSHOPT="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=20 -o ServerAliveInterval=30 -o LogLevel=ERROR"
W=/workspace/bl
pull() { rsync -az -e "ssh $SSHOPT -p $PORT" --exclude '*.tmp' $H:$W/out $H:$W/logs $H:$W/STATUS $H:$W/logs_job.out $RUN/ 2>>$LOG; local rc=$?; [ $rc -eq 0 ] || [ $rc -eq 24 ]; }
cost() { python3 -c "print(round($DPH * ($(date +%s) - $T0) / 3600, 2))"; }
over() { python3 -c "import sys; sys.exit(0 if $(cost) >= $1 else 1)"; }
log "baseline monitor started for instance $IID ($H:$PORT), \$/h $DPH, stop at \$14, hard cap \$15"
while true; do
  pull || log "pull failed — host unreachable? retrying in 5 min"
  S=$(cat $RUN/STATUS 2>/dev/null || echo UNKNOWN)
  log "status $S  elapsed $(( ($(date +%s) - T0) / 60 )) min  cost ~\$$(cost)  $(tail -1 $RUN/logs/job.log 2>/dev/null)"
  case "$S" in DONE|FAILED*) break ;; esac
  if over 14; then
    log "COST STOP: running cost \$$(cost) >= \$14 — killing the remote job"
    ssh $SSHOPT -p $PORT $H "pkill -f bl_job; pkill -f run_baseline.py; pkill -f run_minicheck.py; pkill -f run_ours_gpu.py; echo FAILED_COSTCAP > $W/STATUS" 2>>$LOG
    sleep 10; S=FAILED_COSTCAP; break
  fi
  sleep 300
done
case "$S" in DONE) MODE=done ;; *) MODE=failed ;; esac
TRY=0
while true; do
  TRY=$((TRY + 1))
  pull
  if python3 $(dirname $0)/verify_bl_pull.py $RUN $H $PORT $MODE $(case $RUN in *_ours) echo ours;; *) echo all;; esac) >> $LOG 2>&1; then
    log "final pull VERIFIED (attempt $TRY, mode $MODE, status $(cat $RUN/STATUS))"; break
  fi
  if over 15; then log "HARD CAP \$15 reached with an UNVERIFIED pull — destroying anyway (see verify output above)"; break; fi
  log "final pull NOT verified (attempt $TRY) — instance kept, retrying"
  sleep $([ $TRY -lt 10 ] && echo 60 || echo 300)
done
log "DESTROYING instance $IID (cost ~\$$(cost))"
for i in 1 2 3 4 5; do vastai destroy instance $IID >> $LOG 2>&1 && break; sleep 10; done
sleep 5
if vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; sys.exit(0 if $IID in [i['id'] for i in json.load(sys.stdin)] else 1)"; then
  log "WARNING: $IID still listed — retrying destroy"; vastai destroy instance $IID >> $LOG 2>&1; sleep 5
  vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; sys.exit(0 if $IID in [i['id'] for i in json.load(sys.stdin)] else 1)" \
    && log "ERROR: $IID STILL listed after retry — needs manual destroy" || log "instance $IID destroyed on retry (not listed)"
else
  log "instance $IID destroyed (not listed)"
fi
echo "$(cost)" > $RUN/final_cost_usd
