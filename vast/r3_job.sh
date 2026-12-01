#!/usr/bin/env bash
# Runs ON the vast.ai instance. Usage: bash r3_job.sh <smoke|real>
# Layout: /workspace/r3/{code,data,out/<arm>,cache/<arm>,logs}. Writes /workspace/r3/STATUS (RUNNING|DONE|FAILED:<why>).
set -uo pipefail
MODE=${1:-real}
W=/workspace/r3
mkdir -p $W/out $W/cache $W/logs
echo RUNNING > $W/STATUS
trap 'echo "FAILED:line $LINENO" > $W/STATUS' ERR
set -e
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
# torch.compile'd BitNet unpack/quant helpers fail to compile in this runtime image (vast smoke 2026-10-08);
# eager execution is numerically the same ops (unpack ternary, round/clamp).
export TORCHDYNAMO_DISABLE=1
nvidia-smi --query-gpu=name,memory.total --format=csv | tee $W/logs/gpu.txt
grep -q "4090" $W/logs/gpu.txt || { echo "FAILED:no 4090 visible" > $W/STATUS; exit 1; }
pip install -q "transformers==5.18.0" "accelerate>=1.10" safetensors 2>&1 | tail -2
python -c "import torch, transformers; assert torch.cuda.is_available(); print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))" | tee -a $W/logs/gpu.txt
R=$W/code/r3_run.py
if [ "$MODE" = smoke ]; then
  ARMS=${ARMS:-"qwen bitnet"}; COMMON='"K":24,"limit":24,"max_epochs":2,"patience":1,"ckpt_min":0.5,"budget_after_steps":3'
  declare -A ARM_H=([qwen]=0.25 [bitnet]=0.4)
else
  # amendment R3-B (Shubham): train until val KL stops falling, then +1 h wall time; no epoch cap; hard caps below
  ARMS=${ARMS:-"qwen bitnet"}; COMMON='"K":16000,"max_epochs":1000,"patience":1,"ckpt_min":5,"budget_after_steps":1000000000,"stop_rule":"plateau_plus","plus_hours":1.0'
  declare -A ARM_H=([qwen]=3.0 [bitnet]=4.5)       # per-arm hard deadlines; whole instance capped at 8 h by the local watchdog
fi
for ARM in $ARMS; do
  DT=$([ "$ARM" = bitnet ] && echo fp32 || echo fp16)
  DL=$(python -c "import time; print(int(time.time() + ${ARM_H[$ARM]} * 3600))")
  CFG="{\"data\":\"$W/data\",\"out\":\"$W/out/$ARM\",\"cache\":\"$W/cache/$ARM\",\"arm\":\"$ARM\",\"device\":\"cuda:0\",\"body_dtype\":\"$DT\",\"disk_guard_gb\":60,\"lr\":0.0002,\"batch\":8,\"micro\":2,\"deadline_ts\":$DL,\"reserve_min\":10,\"concurrency\":2,$COMMON}"
  echo "== $ARM $(date -u +%FT%TZ) cfg $CFG" | tee -a $W/logs/job.log
  python $R cache "$CFG" 2>&1 | tee $W/logs/${ARM}_cache.log
  ( python $R train "$CFG" 0 > $W/logs/${ARM}_seed0.log 2>&1 ) & P0=$!
  ( python $R train "$CFG" 1 > $W/logs/${ARM}_seed1.log 2>&1 ) & P1=$!
  wait $P0; wait $P1
  python $R gate "$CFG" 2>&1 | tee $W/logs/${ARM}_gate.log
  python $R predict "$CFG" 2>&1 | tee $W/logs/${ARM}_predict.log
  echo "== $ARM finished $(date -u +%FT%TZ)" | tee -a $W/logs/job.log
done
echo DONE > $W/STATUS
