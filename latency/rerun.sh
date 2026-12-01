#!/bin/bash
cd /root/.openclaw/workspace/bitjudge/latency
mkdir -p results/rerun_quiet
wait_quiet(){ for i in $(seq 1 60); do l=$(cut -d' ' -f1 /proc/loadavg); awk "BEGIN{exit !($l<1.0)}" && return; sleep 10; done; }
for cfg in "TQ2_0 6" "TQ2_0 12" "f16 6" ; do set -- $cfg; wait_quiet; ./bench.sh $1 $2 > results/rerun_quiet/$1-t$2.md; done
for t in 6 12; do wait_quiet; ./bench_bitnetcpp.sh I2_S $t > results/rerun_quiet/bitnetcpp-I2_S-t$t.md; done
wait_quiet; ./bench.sh TQ1_0 12 > results/rerun_quiet/TQ1_0-t12.md
