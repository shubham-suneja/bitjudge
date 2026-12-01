#!/usr/bin/env bash
# On-instance job for the baseline study (PROTOCOL.md §9). Layout: /workspace/bl/{code,data,items,out,logs}, STATUS.
# Order: env -> smoke (qwen2.5-1.5b, minicheck-7b on 20 smoke items; must pass) -> real: ours-gpu, then each prompted
# model on platt then subset, then minicheck. A model that fails is marked out/<key>/FAILED and the job continues.
set -u
W=/workspace/bl; cd $W
mkdir -p out logs
st() { echo "$1" > $W/STATUS; echo "$(date -u +%H:%M:%SZ) STATUS $1" >> logs/job.log; }
log() { echo "$(date -u +%H:%M:%SZ) $*" >> logs/job.log; }
st RUNNING
export HF_HOME=$W/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0   # A3
log "env: C compiler (vLLM/Triton inductor needs one; the runtime image has none — amendment A2)"
(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential) >> logs/apt.log 2>&1 || { st FAILED_ENV_CC; exit 1; }
gcc --version | head -1 >> logs/job.log
log "env: main"
pip install -q "transformers==5.18.0" accelerate safetensors "huggingface_hub>=0.34" nltk >> logs/pip_main.log 2>&1 || { st FAILED_ENV_MAIN; exit 1; }
python -c "import torch, transformers; print('main', torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))" >> logs/job.log 2>&1
log "env: minicheck venv"
python -m venv $W/mc >> logs/pip_mc.log 2>&1 && \
  $W/mc/bin/pip install -q "vllm==0.31.0" "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@b58b9fa69acbd1015ec970fa65dd752413a053d2" nltk >> logs/pip_mc.log 2>&1 \
  || { st FAILED_ENV_MC; exit 1; }
$W/mc/bin/python -c "import torch, vllm; print('mc', torch.__version__, vllm.__version__, torch.cuda.is_available())" >> logs/job.log 2>&1

purge() { rm -rf $W/hf/hub/models--$(echo $1 | sed 's#/#--#'); rm -rf $W/hf_minicheck; }
check() { python code/check_rows.py "$1" "$2" >> logs/job.log 2>&1; }
run_hf() {   # key items_name
  local key=$1 name=$2
  python code/run_baseline.py $key items/$name.jsonl out/$key/$name.jsonl >> logs/$key.log 2>&1
}
run_mc() { $W/mc/bin/python code/run_minicheck.py items/$1.jsonl out/minicheck-7b/$1.jsonl --cache $W/hf_minicheck ${MC_LEN:+--max-model-len $MC_LEN} >> logs/minicheck-7b.log 2>&1; }

# ---------------- smoke (PROTOCOL.md §9): must pass, else FAILED_SMOKE
mkdir -p out/smoke/qwen2.5-1.5b out/smoke/minicheck-7b
log "smoke qwen2.5-1.5b"
python code/run_baseline.py qwen2.5-1.5b items/smoke.jsonl out/smoke/qwen2.5-1.5b/smoke.jsonl >> logs/smoke.log 2>&1
check out/smoke/qwen2.5-1.5b/smoke.jsonl 20 || { st FAILED_SMOKE_QWEN; exit 1; }
log "smoke minicheck-7b"
MC_LEN=""
$W/mc/bin/python code/run_minicheck.py items/smoke.jsonl out/smoke/minicheck-7b/smoke.jsonl --cache $W/hf_minicheck >> logs/smoke.log 2>&1
if ! check out/smoke/minicheck-7b/smoke.jsonl 20; then
  if grep -q "larger than the maximum number of tokens that can be stored in KV cache" logs/smoke.log; then      # PROTOCOL §5 documented remedy
    log "minicheck: KV cache does not fit at 32768 -> max_model_len 16384 (PROTOCOL §5)"; MC_LEN=16384
    rm -f out/smoke/minicheck-7b/smoke.jsonl*
    $W/mc/bin/python code/run_minicheck.py items/smoke.jsonl out/smoke/minicheck-7b/smoke.jsonl --cache $W/hf_minicheck --max-model-len 16384 >> logs/smoke.log 2>&1
  fi
  check out/smoke/minicheck-7b/smoke.jsonl 20 || { st FAILED_SMOKE_MINICHECK; exit 1; }
fi
log "smoke PASSED (MC_LEN='${MC_LEN}')"
st RUNNING_REAL

# ---------------- real
mkdir -p out/ours-gpu
log "ours-gpu"
python code/run_ours_gpu.py code data data/best_seed6.pt items/subset.jsonl out/ours-gpu/subset.jsonl >> logs/ours-gpu.log 2>&1
check out/ours-gpu/subset.jsonl 750 || { touch out/ours-gpu/FAILED; log "ours-gpu FAILED"; }
for key in qwen2.5-1.5b llama3.2-1b gemma2-2b llama3.2-3b phi3.5-mini bitnet-2b4t qwen2.5-7b llama3.1-8b; do
  mkdir -p out/$key
  for name in platt subset; do
    log "$key $name"
    run_hf $key $name
    n=$([ $name = platt ] && echo 300 || echo 750)
    check out/$key/$name.jsonl $n || { touch out/$key/FAILED; log "$key $name FAILED"; break; }
  done
  repo=$(python -c "import sys; sys.path.insert(0,'code'); import run_baseline as R; print(R.MODELS['$key']['repo'])" 2>/dev/null)
  [ -n "$repo" ] && purge $repo
done
mkdir -p out/minicheck-7b
for name in platt subset; do
  log "minicheck-7b $name"
  run_mc $name
  n=$([ $name = platt ] && echo 300 || echo 750)
  check out/minicheck-7b/$name.jsonl $n || { touch out/minicheck-7b/FAILED; log "minicheck-7b $name FAILED"; break; }
done
log "all models attempted"
st DONE
