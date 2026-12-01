#!/usr/bin/env bash
# $5-total guard (operator "5 cap", 2026-10-16): stop run 3's remote job at $4.40 instance cost (prior runs ~$0.20 +
# ours-gpu run reserve); the running monitor then does its normal pull -> verify -> destroy. Never destroys itself.
RUN=$1; read IID DPH < $RUN/instance.txt; T0=$(stat -c %Y $RUN/instance.txt)
URL=$(vastai ssh-url $IID 2>/dev/null); HP=${URL#ssh://}; H=${HP%:*}; P=${HP##*:}
while true; do
  S=$(cat $RUN/STATUS 2>/dev/null); case "$S" in DONE|FAILED*) echo "guard: status $S, exiting"; exit 0;; esac
  C=$(python3 -c "print(round($DPH * ($(date +%s) - $T0) / 3600, 2))")
  if python3 -c "import sys; sys.exit(0 if $C >= ${LIMIT:-4.40} else 1)"; then
    echo "$(date -u +%H:%M:%SZ) guard: cost \$$C >= \$${LIMIT:-4.40} -> stopping remote job" | tee -a $RUN/driver.log
    ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p $P $H "pkill -f bl_job; pkill -f run_baseline.py; pkill -f run_minicheck.py; echo FAILED_COSTCAP > /workspace/bl/STATUS"
    exit 0
  fi
  sleep 60
done
