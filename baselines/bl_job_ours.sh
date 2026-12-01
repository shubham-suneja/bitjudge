#!/usr/bin/env bash
# On-instance job, OURS-ONLY variant (amendment A4): runs run_ours_gpu.py, then the phi3.5-mini re-run (A6), then minicheck-7b (A7). Derived from bl_job.sh; for the baseline study (PROTOCOL.md §9). Layout: /workspace/bl/{code,data,items,out,logs}, STATUS.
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

purge() { :; }
check() { python code/check_rows.py "$1" "$2" >> logs/job.log 2>&1; }
st RUNNING_REAL
mkdir -p out/ours-gpu
log "ours-gpu"
python code/run_ours_gpu.py code data data/best_seed6.pt items/subset.jsonl out/ours-gpu/subset.jsonl >> logs/ours-gpu.log 2>&1
check out/ours-gpu/subset.jsonl 750 || { st FAILED_OURS; exit 1; }
# amendment A6: phi3.5-mini re-run (run 3 aborted it on the Yes/No id-set assertion before producing any row)
mkdir -p out/phi3.5-mini
for name in platt subset; do
  log "phi3.5-mini $name"
  python code/run_baseline.py phi3.5-mini items/$name.jsonl out/phi3.5-mini/$name.jsonl >> logs/phi3.5-mini.log 2>&1
  n=$([ $name = platt ] && echo 300 || echo 750)
  check out/phi3.5-mini/$name.jsonl $n || { st FAILED_PHI; exit 1; }
done
# amendment A7: minicheck-7b full re-run (run 3's host went offline mid-subset; 214/750 rows pulled, kept as a check)
mkdir -p out/minicheck-7b
for name in platt subset; do
  log "minicheck-7b $name"
  $W/mc/bin/python code/run_minicheck.py items/$name.jsonl out/minicheck-7b/$name.jsonl --cache $W/hf_minicheck >> logs/minicheck-7b.log 2>&1
  n=$([ $name = platt ] && echo 300 || echo 750)
  check out/minicheck-7b/$name.jsonl $n || { st FAILED_MINICHECK; exit 1; }
done
st DONE
