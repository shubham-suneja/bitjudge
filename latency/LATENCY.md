# BitNet b1.58 2B4T: CPU prefill latency on this box

Measured 2026-10-03, 15:56 to 17:10 CEST, by a Claude Code subagent.

## Headline

**Student body prefill at 1,024 tokens is about 6.5 s** (TQ2_0, mainline llama.cpp, 12 threads: 158.6 tok/s, so 6,459 ms).
- With 6 threads it is 6,971 ms.
- Microsoft's own bitnet.cpp I2_S kernel (built with gcc) is about 5% faster: 6,146 ms at 12 threads and 6,562 ms at 6 threads.
- The bf16/f16 baseline is about 2.1x slower (13.5 s).

## Machine
- AMD Ryzen 5 3600: 6 cores / 12 threads, AVX2 + FMA + F16C, no AVX-512. 62 GB RAM. Linux 6.8.0-139.
- Compiler: gcc/g++ 13.3.0 (Ubuntu 24.04). cmake 4.4.3 and ninja come from pip, in `venv/`. No system packages were installed.
- Background load: no other process used more than about 3% CPU during the measurements (from a `top` snapshot before each run; see `results/`). The load averages in the files are mostly **our own** benchmark threads; see "Load average" below.

## Software
| Engine | Repo / commit | Build |
|---|---|---|
| mainline llama.cpp | ggml-org/llama.cpp `edd6e2bbdad5930899a93db8fa73c3b61c7b9bcc` (2026-10-03), with a small local patch (below) | `cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DGGML_CUDA=OFF` (CPU backend `-march=native`), gcc 13.3 |
| bitnet.cpp | microsoft/BitNet `0b341e582afbf9e1011f24744b554c96a3477eb5` (2026-07-27); submodule 3rdparty/llama.cpp `390c307752ab` | `cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DBITNET_X86_TL2=OFF -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_CURL=OFF` (`-march=native`). It built cleanly with **gcc**, so clang is not needed. The CMakeLists adds `-fpermissive` for GNU. Before the build I ran `utils/codegen_tl2.py --model bitnet_b1_58-3B --BM 160,320,320 --BK 96,96,96 --bm 32,32,32`, as `setup_env.py` does for 2B4T. That step only writes the TL2 header; the I2_S path does not use it. |

Python side: venv with torch 2.14.1+cpu, transformers, sentencepiece, and gguf-py from the llama.cpp tree (used only for conversion).

### Local patch to mainline llama.cpp (`llama.cpp-local-patch.diff`)
Upstream `convert_hf_to_gguf.py` failed on the 2B4T checkpoint with `Can not map tensor 'model.layers.0.mlp.ffn_sub_norm.weight'`. I made three changes:
1. `gguf-py/gguf/tensor_mapping.py`: map `self_attn.attn_sub_norm` and `mlp.ffn_sub_norm` (the 2B4T names) to ATTN_SUB_NORM and FFN_SUB_NORM.
2. `conversion/bitnet.py`: use the BPE (llama3) vocab when there is no `tokenizer.model`. 2B4T ships only `tokenizer.json`.
3. `src/models/bitnet.cpp`: change the FFN activation from `LLM_FFN_SILU` to `LLM_FFN_RELU_SQR`. 2B4T uses relu²; upstream's graph was written for the older 3B model. This only changes one elementwise op, so it has no measurable effect on latency, but it makes the outputs correct.

Sanity check, greedy decoding: TQ2_0 gives "The capital of France is Paris. Paris is a city in the north of France…". On "What is the capital of Japan?", both TQ2_0 and bitnet.cpp I2_S answer "Tokyo".

## Model files
| File | Source | Size |
|---|---|---|
| `models/bitnet-2b4t-bf16/model.safetensors` | HF `microsoft/bitnet-b1.58-2B-4T-bf16` (master weights) | 4,825,679,400 B |
| `models/bitnet-2b4t-f16.gguf` | converted from the file above, `--outtype f16`. The converter ternarizes W_qkvo/up/gate/down (absmean), so the values are ternary but stored as f16. | 4,834,360,480 B (4.50 GiB) |
| `models/bitnet-2b4t-TQ2_0.gguf` | `llama-quantize … TQ2_0` (token_embd becomes q6_K automatically; it is tied with the output) | 816,230,560 B (770.9 MiB, 2.68 BPW overall) |
| `models/bitnet-2b4t-TQ1_0.gguf` | `llama-quantize … TQ1_0` (token_embd becomes q6_K) | 718,540,960 B (677.8 MiB, 2.36 BPW) |
| `models/bitnet-2b4t-i2s-official/ggml-model-i2_s.gguf` | HF `microsoft/bitnet-b1.58-2B-4T-gguf`, the official packed I2_S file (f16 embeddings) | 1,187,801,280 B (1.10 GiB) |

## Results
Command: `llama-bench -m <model> -p 512,1024,2048 -n 0 -t {6,12} -r 5`. These are llama-bench defaults: n_batch=2048, n_ubatch=512, flash-attn=auto, and logits only for the last token, so the lm_head cost is negligible.

ms per prompt = N / (tok/s) × 1000. The "quiet" rows were re-run after waiting for the 1-min load to fall below 1.0. Back-to-back runs (`results/run1_backtoback/`) agree within about 3% everywhere (the largest gap is TQ2_0 pp2048 at 12 threads, whose quiet run had ±8 tok/s spread).

| Engine / type | threads | pp512 tok/s (ms) | pp1024 tok/s (ms) | pp2048 tok/s (ms) | 1-min load before run | run |
|---|---|---|---|---|---|---|
| llama.cpp **TQ2_0** | 6 | 153.83 ± 0.30 (3,328) | 146.89 ± 0.30 (**6,971**) | 133.42 ± 0.31 (15,350) | 0.95 | quiet |
| llama.cpp **TQ2_0** | 12 | 165.64 ± 1.93 (3,091) | 158.55 ± 2.00 (**6,459**) | 137.78 ± 8.13 (14,864) | 0.98 | quiet |
| llama.cpp TQ2_0 | 6 | 153.88 ± 0.41 | 146.95 ± 0.18 | 133.52 ± 0.25 | 0.87 | back-to-back |
| llama.cpp TQ2_0 | 12 | 165.34 ± 2.67 | 156.53 ± 1.24 | 141.56 ± 0.57 | 5.49 (self) | back-to-back |
| llama.cpp TQ1_0 | 6 | 73.72 ± 0.09 (6,945) | 72.31 ± 0.06 (14,161) | 69.00 ± 0.46 (29,681) | 11.6 (self) | back-to-back |
| llama.cpp TQ1_0 | 12 | 83.29 ± 0.81 (6,147) | 81.31 ± 0.18 (12,594) | 76.69 ± 0.22 (26,705) | 0.98 | quiet |
| llama.cpp f16 | 6 | 77.86 ± 0.04 (6,576) | 75.95 ± 0.06 (13,483) | 72.48 ± 0.05 (28,256) | 0.94 | quiet |
| llama.cpp f16 | 12 | 76.36 ± 1.00 (6,705) | 75.18 ± 0.17 (13,621) | 71.32 ± 1.16 (28,716) | 6.33 (self) | back-to-back |
| bitnet.cpp **I2_S** | 6 | 164.88 ± 2.28 (3,105) | 156.04 ± 0.35 (**6,562**) | 139.13 ± 0.44 (14,720) | 0.92 | quiet |
| bitnet.cpp **I2_S** | 12 | 176.91 ± 3.73 (2,894) | 166.62 ± 1.77 (**6,146**) | 146.87 ± 1.27 (13,944) | 0.92 | quiet |

Note: bitnet.cpp's llama-bench labels the I2_S file "Q1_0". This is a type-name display quirk in the fork; the file is ggml-model-i2_s.gguf.

### Load average
- **"self"**: the load was left over from the previous benchmark, run seconds earlier. `top` showed no other process above about 3% CPU.
- **load_after values of 6 to 12** are our own 6 or 12 benchmark threads.
- **Repeats:** every configuration that is reported for one thread count only, or that feeds the headline, was repeated after the 1-min load fell below 1.0. The quiet and back-to-back numbers match.
- **Raw output:** `results/rerun_quiet/*.md` (quiet) and `results/run1_backtoback/*.md`. Each file records load_before, load_after and a timestamp.

### Ternary speedup vs f16, pp1024, best thread count
| Engine / type | Speedup vs f16 |
|---|---|
| TQ2_0 | 2.09x |
| I2_S | 2.19x |
| TQ1_0 | 1.07x |

- **TQ1_0 is slow:** its base-3 unpacking costs too much for compute-bound prefill, so do not use it for this.
- **Thread scaling:** SMT (12 vs 6 threads) gives only +6 to 8%, because prefill is compute-bound on the 6 physical cores.

## Student latency estimate
- **Body prefill at 1,024 tokens: about 6.5 s per prompt.** The measured TQ2_0 figure is **6,459 ms** at 12 threads (6,971 ms at 6 threads), on an idle Ryzen 5 3600.
- **Range and per-token rate:** for ~1,000-token inputs, use about 6.3 to 7.0 s, which is roughly 6.3 to 6.8 ms per token.
- **bitnet.cpp:** with Microsoft's I2_S kernels the same pass takes 6,146 ms (12 threads). That is ~5% faster, so for this model and CPU the choice of ternary kernel hardly matters.
- **Scaling with length:** cost per token grows with length because attention is quadratic. 512 tokens takes about 3.1 s, and 2,048 takes about 14.9 s.
- **Not included:** the ~112M-param fp32 head is not in this figure. If the head runs over all 1,024 token states, it adds about 2×112M×1024 ≈ 0.23 TFLOP. That could be a few hundred ms more in PyTorch fp32 on this CPU, so measure it separately. If the head pools first, its cost is negligible.

## Caveats (why the number may not be fully representative)
- **TQ2_0 is not I2_S.** TQ2_0 is llama.cpp's generic 2-bit ternary block format (256-element blocks with an fp16 scale per block), computed by `ggml_vec_dot_tq2_0_q8_K`. bitnet.cpp's I2_S has one scale per tensor and its own GEMM. Both are measured here; they differ by about 5%.
- **Activations are int8 in both paths, but quantized differently.** llama.cpp's TQ2_0 path quantizes activations to Q8_K: int8 with one float scale per 256 elements. bitnet.cpp quantizes to int8 with per-token absmax, which is closer to the BitNet training recipe. So the llama.cpp path is not "fp activations". Its numerics differ slightly from the reference model, which matters for accuracy but not for latency.
- **The weights come from the master bf16 checkpoint.** They were ternarized by the converter's absmean `weight_quant`, which matches the online quantization in training. The I2_S numbers use Microsoft's pre-packed file instead.
- **Small graph differences.** Embeddings are q6_K in the TQ files and f16 in I2_S. The tied lm_head is evaluated for only one token. Neither matters for prefill time.
- **Kernel and compiler.** The bitnet.cpp TL2 (LUT) kernel was not tried; TL2 is OFF, which is the setup_env default. bitnet.cpp was built with gcc rather than the recommended clang. clang might be a few % faster, but outputs were coherent.
- **Batch and process settings.** These are single-prompt, batch-1, single-process numbers. Running several prompts concurrently, or with another heavy job on the box, would change per-prompt latency.
- **Not part of the timing.** Model load time (about 0.5 s with a warm page cache) and tokenization are excluded. llama-bench runs one warmup pass, then reports the mean of 5 repetitions.

## Reproduce
```
cd /root/.openclaw/workspace/bitjudge/latency
./bench.sh TQ2_0 12            # mainline llama.cpp, models/bitnet-2b4t-<TYPE>.gguf
./bench_bitnetcpp.sh I2_S 12   # bitnet.cpp, official I2_S gguf
./rerun.sh                     # quiet-machine reruns (waits for loadavg < 1.0)
```
