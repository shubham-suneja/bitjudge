#!/bin/bash
# usage: bench.sh QUANT THREADS
cd /root/.openclaw/workspace/bitjudge/latency
out=results/bitnetcpp-$1-t$2.md; mkdir -p results
{ echo "load_before: $(cat /proc/loadavg)"; echo "other procs >20% CPU (top snapshot):"; top -bn2 -d1 | awk "/^top -/{n++} n==2 && \$9+0>20 {print \"  \" \$0}"; date -Is
  bitnet.cpp/build/bin/llama-bench -m models/bitnet-2b4t-i2s-official/ggml-model-i2_s.gguf -p 512,1024,2048 -n 0 -t $2 -r 5 -o md 2>/dev/null
  echo "load_after: $(cat /proc/loadavg)"; } > $out
cat $out
