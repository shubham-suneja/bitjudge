#!/usr/bin/env bash
# Runs ON a vast.ai instance (ROUND4_BRIEF.md). Usage: SEEDS="a b" bash r4_job.sh <smoke|real>
# One instance = one seed pair, BOTH arms (control first, then ternary), the two seeds training concurrently on the
# one 4090 exactly as in round 3. NO wall caps (R3-C): training stops only on val-KL plateau + 1 h per seed.
# Layout: /workspace/r4/{code,data,out/<arm>,cache/<arm>,logs}. Writes /workspace/r4/STATUS (RUNNING|DONE|FAILED:<why>).
set -uo pipefail
MODE=${1:-real}
W=/workspace/r4
mkdir -p $W/out $W/cache $W/logs
echo RUNNING > $W/STATUS
trap 'echo "FAILED:line $LINENO" > $W/STATUS' ERR
set -e
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
export TORCHDYNAMO_DISABLE=1      # BitNet unpack under torch.compile fails in this image; eager is bit-identical (round 3)
nvidia-smi --query-gpu=name,memory.total --format=csv | tee $W/logs/gpu.txt
grep -q "4090" $W/logs/gpu.txt || { echo "FAILED:no 4090 visible" > $W/STATUS; exit 1; }
pip install -q "transformers==5.18.0" "accelerate>=1.10" safetensors 2>&1 | tail -2
python -c "import torch, transformers; assert torch.cuda.is_available(); print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))" | tee -a $W/logs/gpu.txt
R=$W/code/r4_run.py
read SA SB <<< "${SEEDS:?SEEDS=\"a b\" required}"
if [ "$MODE" = smoke ]; then
  COMMON='"K":24,"limit":24,"max_epochs":3,"patience":1,"ckpt_min":0.5,"stop_rule":"plateau_plus","plus_hours":0.02'
else
  COMMON='"K":14000,"max_epochs":1000,"patience":1,"ckpt_min":5,"stop_rule":"plateau_plus","plus_hours":1.0'
fi
for ARM in ${ARMS:-qwen bitnet}; do
  DT=$([ "$ARM" = bitnet ] && echo fp32 || echo fp16)
  CFG="{\"data\":\"$W/data\",\"out\":\"$W/out/$ARM\",\"cache\":\"$W/cache/$ARM\",\"arm\":\"$ARM\",\"device\":\"cuda:0\",\"body_dtype\":\"$DT\",\"disk_guard_gb\":60,\"lr\":0.0002,\"batch\":8,\"micro\":2,\"seeds\":[$SA,$SB],$COMMON}"
  echo "== $ARM seeds $SA $SB $(date -u +%FT%TZ) cfg $CFG" | tee -a $W/logs/job.log
  python $R cache "$CFG" 2>&1 | tee $W/logs/${ARM}_cache.log
  ( python $R train "$CFG" $SA > $W/logs/${ARM}_seed$SA.log 2>&1 ) & P0=$!
  ( python $R train "$CFG" $SB > $W/logs/${ARM}_seed$SB.log 2>&1 ) & P1=$!
  wait $P0; wait $P1
  python $R predict "$CFG" 2>&1 | tee $W/logs/${ARM}_predict.log
  echo "== $ARM finished $(date -u +%FT%TZ)" | tee -a $W/logs/job.log
done
echo DONE > $W/STATUS
