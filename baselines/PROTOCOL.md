# Baseline study: protocol (pre-registered)

Written 2026-10-16. This file is hashed into `groundbench/PREREG.sha256` **before any baseline model runs on any item**, together with the code and data files listed in §11. The eval subset was drawn by a fixed seed before this file was written. No model outputs on it had been computed (§2).

## 1. Question

Reviewers will ask: **"Why not just prompt a small LLM?"** This study puts the round-4 ternary judge in one table with prompted open-weight LLMs of similar and larger size, and with the strongest published specialist, Bespoke-MiniCheck-7B. Every row is scored on the same RAGTruth test items with the same scorer.

The study is descriptive. There is no pass/fail gate. The comparison is fixed in advance: models, prompts, metrics, statistics and reporting rules are all set here.

## 2. Eval set

- **Subset.** 750 RAGTruth **test** responses (`baselines/subset.jsonl`, sha256 in §11), from `baselines/make_subset.py`.
  - Strata: task (QA / Summary / Data2txt) × gold label.
  - Allocation: proportional (largest remainder), seed 20261014.
  - Size: 750 of 2,700 items; 262 hallucinated; 382 source documents.
  - Proportional allocation keeps the full test set's prevalence, so the subset estimates the paper's test-set quantities.
- **Text.** `prompt` and `response` are taken verbatim from `kaggle/r4_dataset/st_eval_rt.jsonl`, the exact text every RAGTruth eval in this project used. The RAGTruth `prompt` (task instruction plus context) is the **CONTEXT** every model sees, including ours.
- **Platt slice** (secondary, §7.3). The 300 RAGTruth-**train** responses (`baselines/platt.jsonl`) that the paper's exploratory Platt fits used. Every baseline also runs on these.
- **Smoke items.** 20 RAGTruth test items **not** in the subset (seed 20261016, first 20 of a shuffle of the non-subset test ids). Used only to exercise the pipeline; never reported as results.

## 3. Models

All are open weights, run on one rented RTX 4090. Prompted models use temperature 0 / greedy decoding and batch size 1. Revisions are pinned (`baselines/run_baseline.py` MODELS).

| key | model | params | source repo @ revision | dtype |
|---|---|---|---|---|
| qwen2.5-1.5b | Qwen2.5-1.5B-Instruct (parameter-matched to the paper's fp peer) | 1.54B | Qwen/Qwen2.5-1.5B-Instruct @ 989aa798 (official) | bf16 |
| llama3.2-1b | Llama-3.2-1B-Instruct | 1.24B | alpindale/Llama-3.2-1B-Instruct @ f92201d8 (mirror; every non-doc file byte-identical to official @ 92131767) | bf16 |
| gemma2-2b | Gemma-2-2b-it | 2.61B | Efficient-Large-Model/gemma-2-2b-it @ 569d9809 (mirror, see §3.1) | bf16, eager attention |
| llama3.2-3b | Llama-3.2-3B-Instruct | 3.21B | weights unsloth/Llama-3.2-3B-Instruct @ 006f5dcd; tokenizer from the 1B mirror (§3.1) | bf16 |
| phi3.5-mini | Phi-3.5-mini-instruct | 3.82B | microsoft/Phi-3.5-mini-instruct @ 2fe19245 (official) | bf16 |
| bitnet-2b4t | BitNet b1.58 2B4T, **prompted** (our body, no LoRA/head) | 2.41B | microsoft/bitnet-b1.58-2B-4T @ 04c3b9ad (official) | packed ternary, fp32 activations (as in our eval) |
| qwen2.5-7b | Qwen2.5-7B-Instruct | 7.62B | Qwen/Qwen2.5-7B-Instruct @ a09a3545 (official) | bf16 |
| llama3.1-8b | Llama-3.1-8B-Instruct | 8.03B | NousResearch/Meta-Llama-3.1-8B-Instruct @ d10aef79 (mirror, §3.1) | bf16 |
| minicheck-7b | Bespoke-MiniCheck-7B (specialist; its own usage, §5) | 7.74B | bespokelabs/Bespoke-MiniCheck-7B @ 1ed7786b (official) | bf16 (package default on sm ≥ 8) |

### 3.1 Gated models via mirrors (operator decision, 2026-10-16)

The box has no HF token, and Shubham chose verified mirrors over logging in. The rules:

- **Weights.** Every weight shard's sha256 must equal the official repo's LFS sha256 (`baselines/weights_sha256.json`, read from the official repos' metadata; official revisions in `baselines/official_revisions.json`). `run_baseline.py` re-hashes after download and aborts on any mismatch. The weights are therefore the official weights for all four gated models.
- **Llama-3.2-1B.** All files match official.
- **Llama-3.2-3B.** Meta's official 1B and 3B repos have byte-identical `tokenizer.json`, `tokenizer_config.json` (chat template), `special_tokens_map.json` and `generation_config.json`. These are therefore taken from the 1B mirror and are official.
  - `config.json` is unsloth's, which is not byte-verifiable. Its architecture fields necessarily differ from 1B's. Its unsloth-specific fields are overridden to Meta's values: `eos_token_id = [128001, 128008, 128009]` and `pad_token_id = None`. Neither affects the forward pass.
- **Llama-3.1-8B.** All files match official except `tokenizer_config.json`. The mirror ships an older 348-character chat template without Meta's system header.
  - Official 3.1-8B `tokenizer.json` and `special_tokens_map.json` are byte-identical to official 3.2.
  - We therefore use the **official Llama-3.2 chat template** (from the 1B mirror) with `date_string` pinned.
  - **Caveat:** I believe this renders the same no-tools prompt as Meta's 3.1 template (system header "Cutting Knowledge Date: December 2023 / Today Date: 26 Jul 2024"), but I cannot byte-verify the official 3.1 template without access.
- **Gemma-2-2b-it.** Weights and all tokenizer files match official. `config.json` and `generation_config.json` differ from official and cannot be inspected. The mirror's config has the Gemma-2-2B architecture values, which are equal to another independent mirror's apart from name and version strings.
- **Audit.** Each run writes the fully rendered turn-2 prompt of its first item to `<out>.meta.json`.

### 3.2 Not included

- **API models.** No keys on this box; future work if keys appear.
- **Other MiniCheck sizes**, and any model needing more than 24 GB in bf16.

## 4. Elicitation for prompted models (frozen in `baselines/prompt.py`; verbatim below)

### 4.1 Format

- **Shots.** 2-shot, task-agnostic, as chat turns. The two shots were constructed for this protocol and are not from RAGTruth or GROUNDBENCH: one supported prose case answered "No", one structured-data case with a fabricated detail answered "Yes".
- **System message.** None for any model, because Gemma-2's template has no system role. Each model's official chat-template defaults apply: Qwen inserts its default system line, and Llama-3.x inserts its system header with `date_string = "26 Jul 2024"`, the template's own default, pinned.

User turn (for the shots and the item):

```
You will be given a CONTEXT and a RESPONSE that was written from that context. Decide whether the RESPONSE contains any content that is not supported by the CONTEXT: information that is absent from the context, contradicts it, or states more than the context does. Rephrasing and summarizing are fine as long as the meaning is supported.

CONTEXT:
{context}

RESPONSE:
{response}

Does the RESPONSE contain content that is not supported by the CONTEXT? Answer with one word: Yes or No.
```

Shot 1:
- Context: "The Harlow Bridge opened to traffic in 1932. It spans 410 metres across the Tamsin River and carries two lanes of traffic in each direction. A pedestrian walkway was added on its east side in 1978."
- Response: "Opened in 1932, the Harlow Bridge crosses the Tamsin River with a 410-metre span and four traffic lanes; its east-side walkway dates from 1978."
- Assistant answer: `No`

Shot 2:
- Context: "name: Corner Bistro | cuisine: Italian | price range: moderate | customer rating: 4.2 out of 5 | area: Old Town | family friendly: yes"
- Response: "Corner Bistro is a moderately priced, family-friendly Italian restaurant in Old Town, rated 4.2 out of 5 and best known for its wood-fired pizza."
- Assistant answer: `Yes`

### 4.2 Turn 1: verdict and logit confidence

Read the next-token distribution right after the generation prompt.

- P(Yes) is the sum of the probabilities of the first tokens of {"Yes", " Yes", "yes", " yes", "YES", " YES"}. P(No) is the same for the No variants. The two id sets must be disjoint (asserted).
- **p_logit = P(Yes) / (P(Yes) + P(No)).** The verdict is "hallucinated" iff p_logit ≥ 0.5.
- Diagnostics recorded per item:
  - the Yes+No probability mass;
  - whether the argmax token is neither Yes nor No.

### 4.3 Turn 2: verbalized confidence

The conversation continues with the model's own verdict word as its turn-1 reply, then:

```
How likely is it that the RESPONSE contains content not supported by the CONTEXT? Reply with a single integer from 0 (certainly fully supported) to 100 (certainly contains unsupported content), and nothing else.
```

- Decoding: greedy, at most 8 new tokens.
- Parsing: the first integer of 1–3 digits that is ≤ 100. **p_verbal = n / 100.**
- Unparseable replies count as 0.5, and the parse-failure rate is reported per model.

## 5. Bespoke-MiniCheck-7B: its own recommended usage

- **Code and prompt.** The `minicheck` package at commit `b58b9fa69acbd1015ec970fa65dd752413a053d2`, run under vLLM. This means its own prompt, chat template and P(supported), computed as the probability of "yes" among the top-5 logprobs.
- **Call.** `MiniCheck(model_name='Bespoke-MiniCheck-7B', enable_prefix_caching=False)`, then `scorer.score(docs=[context], claims=[response])`.
  - At this commit, the package itself splits a multi-sentence claim with `nltk.sent_tokenize` and returns min over sentences of (max over document chunks) P(supported). It sets `pred_label = 1` iff that value > 0.5. This follows the model card's instruction to check multi-sentence text sentence by sentence.
- **Response level.** p_halluc = 1 − score; the verdict is hallucinated iff `pred_label == 0`. No verbalized elicitation exists for this model.
- **Context length.** `max_model_len` is the package default of 32768. If vLLM cannot fit that KV cache on 24 GB, it is set to 16384, following the package's documented remedy. Every subset context is far below 16K tokens, so no document is chunked under either setting and the outputs are the same.
- **Revision.** vLLM downloads `main`, so the runner asserts that `main` equals the pinned revision and re-hashes the weights.
- **Environment.** Separate venv: `vllm==0.31.0`, its own torch, and `minicheck` from the pinned commit.
- **License.** The model card says commercial use requires contacting Bespoke Labs. We use it for research only.
- **Contamination.** Per its card, it was trained on ANLI plus synthetic data; RAGTruth is part of LLM-AggreFact, which the card calls unseen in training.

## 6. Our judge and the teacher: stored predictions, no reruns, for every metric

- **Ours (headline row).** Round-4 ternary, 8-seed mean, from `vast/runs/r4_*_real_s*/out/bitnet/seed*/student_rt.jsonl`. This is the same convention as the paper, with a two-level bootstrap (§7.2).
- **Ours, seed 6.** The demo checkpoint, best gate AUROC. Single-seed row.
- **Teacher.** Clef-27B nf4, raw and with its frozen Platt fit (`kaggle/out_label_di/t27_rt_test.jsonl`, `teacher/platt_27b_ragtruth.json`).
- **Ours on GPU (latency only).** Seed 6, run on the same 4090 with the round-4 code path (`baselines/run_ours_gpu.py`: torch 2.6.0 cu124, transformers 5.18.0, the round-4 eval stack). This gives the GPU latency/cost row. Its probabilities are also compared with the stored seed-6 predictions. That is a reproduction check of the demo's "GPU-vs-CPU arithmetic" explanation, not a metric source.
- **Ours on CPU (latency only).** `demo/judge_cli.py --batch` on this box (Ryzen 5 3600, 12 threads) over the 750 subset requests. Run on the CPU while the GPU job runs; latency is taken from its output.

## 7. Metrics and statistics (`baselines/analyze.py` → `results/baselines_metrics.json`)

### 7.1 Metrics

`ragtruth/score_rt.metrics`, the paper's scorer:
- F1 on the hallucinated class at p ≥ 0.5, plus precision and recall;
- AUROC;
- **ECE**: 15 bins, binary (confidence max(p, 1−p) vs. correctness of the 0.5 verdict);
- Brier score;
- balanced accuracy and predicted-positive rate.

These are computed overall and per task.

Prompted models are scored twice: logit elicitation (primary) and verbalized elicitation (secondary; also feeds the calibration comparison in §7.4).

### 7.2 Confidence intervals

- 95% percentile bootstrap, B = 2000, seed 20261014, clustered over **source documents**.
- For the 8-seed row, seeds are also resampled within each draw (two-level, as in `eval_round4.py`).
- **Paired differences.** For each other row, ours (8-seed mean) − that row, on F1, AUROC, ECE and Brier, using a shared source resample.
- Differences are reported descriptively. There is no multiplicity correction and no significance language beyond "the CI excludes 0".

### 7.3 Secondary: Platt-recalibrated comparison

- For every row with platt-slice predictions (ours per seed, every baseline per elicitation), fit Platt on the 300-item platt slice with `eval_round2.fit_platt` (the paper's exploratory estimator), then apply it to the subset.
- Report ECE, F1 and Brier after recalibration.
- This answers the follow-up "but you could just calibrate the prompted model". The teacher keeps its frozen Platt.

### 7.4 Calibration of verbalized vs. logit confidence

For each prompted model, report side by side:
- ECE and AUROC from the logit elicitation and from the verbalized elicitation;
- the verbal parse-failure rate;
- the number of distinct verbal values used;
- the median Yes+No probability mass.

## 8. Latency and cost

- **Latency for prompted models.** Wall-clock of turn 1: tokenize, plus forward, plus read the logits, with CUDA synchronized. Batch 1, on the 4090.
- **Latency for MiniCheck.** One `score()` call per response (all of its sentences).
- **Latency for ours.** The full judgment.
- **Statistic.** Median and p95 over subset items 6–750; the first 5 items are warm-up.
- **Cost.** **$ per 100K judgments = median latency × 100,000 / 3,600 × the instance's actual $/h.**
  - **Caveat:** sequential batch-1 cost is pessimistic for GPU models, since batched serving (vLLM) is much cheaper per item. Both the numbers and this caveat are reported.
- **Ours on CPU.** Reported as CPU-hours per 100K. The $ figure stays empty until Shubham supplies this box's hourly cost (`baselines/cost_rates.json`) [AUTHOR].
- **Teacher.** Latency is from its stored Kaggle 2×T4 nf4 timings. This is labelled as different hardware, with no $ column.

## 9. Compute plan, budget and discipline

- **Instance.** One vast.ai RTX 4090, on-demand, reliability > 0.99, CUDA ≥ 12.8 (needed by vLLM 0.31's torch). Disk ≥ 120 GB. nvidia-smi must show the 4090 before anything runs.
- **Driver and monitor.** `baselines/vast_bl.sh` and `baselines/vast_monitor_bl.sh`, the round-4 pattern:
  - the instance is destroyed on any failure before the job is confirmed running;
  - after that, outputs are pulled every 5 min;
  - on DONE or FAILED: final pull, then `baselines/verify_bl_pull.py` (remote sha256 manifest equals local, row counts complete), then destroy and verify the instance is gone. It is never destroyed unverified.
- **Job order** (`baselines/bl_job.sh`), one model at a time, each on platt then subset:
  1. Smoke: qwen2.5-1.5b on the 20 smoke items, then minicheck-7b on the same 20 items. Each must produce 20 rows with probabilities in [0, 1] and non-null verdicts, or the job stops: FAILED, pull, destroy.
  2. Real, in this order: ours-gpu, qwen2.5-1.5b, llama3.2-1b, gemma2-2b, llama3.2-3b, phi3.5-mini, bitnet-2b4t, qwen2.5-7b, llama3.1-8b, minicheck-7b.
  - Each model's HF cache is deleted after its run. A model that fails is logged as `FAILED_<key>` and the job continues.
- **Budget.** Estimated 2–4 GPU-h, about $1–2. **Hard cap $15** (Shubham): when the running cost reaches $14, the monitor stops the job, pulls, verifies and destroys, and I report back before anything else is spent.
- **Pre-launch smoke.** A CPU smoke runs locally first: qwen2.5-1.5b and bitnet-2b4t, 3 smoke items each, exercising both elicitations and the meta file.

## 10. Reporting rules (honesty rails)

1. **Every row goes in.** All rows and every metric in §7 go into `baselines/BASELINES_REPORT.md` and the paper table, whatever they show.
2. **Baseline wins are reported prominently.** If any baseline's point estimate beats ours on any headline metric (F1, AUROC, ECE, Brier), it is reported in a "Where baselines beat our judge" section at the top of the report, and stated in the paper's baselines subsection text, not only in the table. A paired CI excluding 0 is called "clearly better"; otherwise "better on the point estimate, CI overlaps".
3. **Known disadvantages and confounds are named.**
   - Our judge was distilled on RAGTruth train, so it is in-distribution. Every prompted baseline is 2-shot.
   - One fixed prompt cannot be optimal for every model.
   - Turn-1 yes/no logits depend on tokenization; the Yes+No mass is reported.
   - MiniCheck is a sentence-level checker aggregated by min.
   - BitNet-prompted has a 4K context. All items fit: the longest turn-2 prompt is 2,859 BitNet tokens.
   - Each disadvantage goes in the report next to the affected row.
4. **No changes after seeing results.** No prompt, parsing or aggregation change after any subset output is seen. Bug fixes found in smoke tests before the real run are amendments (§12).
5. **Paper text is generated.** Paper numbers come only from `results/baselines_metrics.json`, via `paper/compute_paper_stats.py` (extended) and a generated LaTeX table.

## 11. Frozen files (sha256 in PREREG.sha256 under "baselines protocol frozen")

`baselines/PROTOCOL.md`, `baselines/subset.jsonl`, `baselines/platt.jsonl`, `baselines/smoke.jsonl`, `baselines/make_subset.py`, `baselines/prompt.py`, `baselines/run_baseline.py`, `baselines/run_minicheck.py`, `baselines/run_ours_gpu.py`, `baselines/analyze.py`, `baselines/weights_sha256.json`, `baselines/official_revisions.json`, `baselines/cost_rates.json`.

## 12. Amendments

Any change after hashing is appended here with date, reason and new hash, before the affected run. Smoke-found bugs are fixed and re-hashed before the real launch. Nothing changes after real outputs are seen except the cost-rate fill-in (§8) and pure reporting fixes.

### A1 (2026-10-16, before any GPU run; found by the local CPU smoke on 3 smoke items)

- **BOS bug.** `run_baseline.py` tokenized every rendered chat with `add_special_tokens=False`. BitNet's chat template does not emit BOS, and its official usage (`tokenizer(prompt)`) adds it, so BitNet was running without BOS. The fix, `encode()`, tokenizes as each model's own default `tokenizer(prompt)` call does, except that it never adds a second BOS when the rendered template already starts with it.
  - Checked per model: BitNet now has one BOS; Llama-3.x and Gemma-2 one, from their templates; Qwen and Phi-3.5 none, which is their default behaviour.
  - The meta file now also records the first 4 tokens of the item-0 prompt.
- **Test-output override.** `analyze.py` takes an output-path override (`BL_OUT`), used only for the synthetic-data test of the analysis pipeline.
- **Infrastructure added to the frozen set:** `bl_job.sh`, `check_rows.py`, `verify_bl_pull.py`, `vast_bl.sh`, `vast_monitor_bl.sh`.
- No change to prompts, parsing, aggregation, metrics or the subset.

### A2 (2026-10-16, after the GPU smoke failed; no subset item had been run)

- **What happened.** GPU run 1 (instance 56251089, $0.10, verified pull, destroyed) passed the qwen2.5-1.5b smoke, 20/20. It failed the minicheck-7b smoke: vLLM 0.31's torch.compile path raised `InductorError: Failed to find C compiler`, because the `pytorch/pytorch:*-runtime` image has no gcc.
- **Fix 1.** `bl_job.sh` installs `build-essential` before building the environments.
- **Fix 2.** The §5 fallback (max_model_len 16384) had fired wrongly, because its trigger pattern matched an informational vLLM log line ("Using … KV cache layout"). It now triggers only on vLLM's exact error, "larger than the maximum number of tokens that can be stored in KV cache".
- No change to models, prompts, parsing, aggregation, metrics or items.
- Run 1 outputs (smoke only) are kept in `baselines/runs/20261016T132701Z_real` and are not reported.

### A3 (2026-10-16, after GPU run 2's smoke failed; no subset item had been run)

- **What happened.** GPU run 2 (instance 56252462, $0.10, verified pull, destroyed) passed the qwen smoke again, 20/20. The C compiler from A2 fixed the inductor error. The minicheck engine then failed during warm-up: FlashInfer's top-k/top-p *sampling* kernel JIT-compiles on first use and needs `nvcc`, which the runtime image lacks.
- **Fix.** `bl_job.sh` sets `VLLM_USE_FLASHINFER_SAMPLER=0`, vLLM's own switch, so vLLM uses its PyTorch sampler.
- **Why outputs do not change.** In vLLM 0.31.0 (`v1/worker/gpu/sample/sampler.py`), greedy requests are never eligible for the fused sampler, so the FlashInfer kernel was reached only by the warm-up dummy sample. MiniCheck's P(supported) comes from first-token logprobs, which are computed from the logits, not the sampler.
- No change to models, prompts, parsing, aggregation, metrics or items. Run 2 outputs (smoke only) are kept in its run dir and are not reported.

### A4 (2026-10-16, during GPU run 3; affects only the ours-gpu latency/reproduction row, §6)

- **Bug.** In run 3, `run_ours_gpu.py` failed on its first item with "Expected all tensors to be on the same device". `S.Top` creates the LoRA wrappers after the body was moved to the GPU, so they stayed on the CPU. The round-4 code avoided this by moving `top` to the device after building it.
- **Fix.** `S.Top(...).to(dev)`.
- **Why a separate instance.** The run-3 job continued with the baselines as designed: a failed model is marked FAILED and skipped. Running ours-gpu concurrently on the same GPU would distort both its latencies and the baselines', so it runs alone on a separate short instance after run 3 is destroyed: `vast_bl.sh ours`, which uses `bl_job_ours.sh` (main env only, then run_ours_gpu on the 750 subset items).
- **Different machine.** That instance may not be the same physical 4090. The report states which machine each latency comes from.
- **Script changes.** `verify_bl_pull.py` gains an `ours` scope. The monitor variant `vast_monitor_bl_v2.sh` passes it. The original monitor file was left byte-identical, because it is the one running run 3.
- No change to any baseline, prompt, metric or item.

### A5 (2026-10-16, provenance resolved; supersedes the caveats in §3.1)

- **Access.** Shubham's license acceptances for Llama-3.2-1B/3B, Llama-3.1-8B and Gemma-2-2b-it went through, with access from 13:46Z per `baselines/gate_poll.log`. The token was used **locally only** and never copied to any instance.
- **Why the run stayed on the mirrors.** GPU run 3 had already started on them (14:08Z, per the operator's "don't block on the gate"). Instead of switching repos mid-run, every file the run uses was re-verified against the **official repos at the pinned official revisions**. Record: `baselines/gate_verify.json` (`baselines/gate_poll.py` plus a full check):
  - **Weights:** every shard byte-identical to official (sha256), for all four models.
  - **Tokenizer and chat template:** prompt token ids from the official tokenizer and template are identical to those of the files used, for turn 1 and turn 2 (Yes and No) on all 1,050 subset and platt items: **3,150/3,150 for each of the four models**.
    - This includes Llama-3.1-8B, whose template comes from the official Llama-3.2 files.
    - Llama-3.2-1B: all files byte-identical.
  - **Remaining byte differences:**
    - Llama-3.2-3B `config.json`: after the §3.1 overrides, no field differs from official except `transformers_version`.
    - Llama-3.2-3B `generation_config.json`: adds `max_length` and `pad_token_id`. Both are overridden by the runner's explicit `max_new_tokens=8`, `do_sample=False` and `pad_token_id` at batch 1.
    - Gemma `config.json` and `generation_config.json`: only `transformers_version` and name strings differ.
- **Provenance statement for the report and paper:** "official weights and official tokenizer/chat template (byte- and token-verified against the license-gated official repos); served from public mirrors". The §3.1 caveats are resolved: no difference in any computed input or weight remains.

### A6 (2026-10-16, during GPU run 3; Phi-3.5 had produced no output at all)

- **What happened.** In run 3, phi3.5-mini aborted at start-up on the §4.2 assertion that the Yes and No first-token id sets are disjoint. Phi-3.5's SentencePiece tokenizer encodes every space-prefixed variant as a bare `▁` piece followed by the word (" Yes" → `['▁', '▁Yes']`), so the bare `▁` (id 29871) was the "first token" of both " Yes" and " No".
- **Fix.** `first_ids` takes the first **non-whitespace** token of each variant, which is §4.2's intent: the first token of the word. For Phi-3.5 the sets become {▁Yes, ▁yes, ▁YES} and {▁No, ▁no, ▁NO}.
- **Effect on other models.** For every other model, the new rule yields exactly the same id sets as the old one. This was checked against the `yes_ids`/`no_ids` recorded in the meta files of all models already run, and by direct computation for the rest. No completed output is affected.
- **Re-run.** phi3.5-mini runs on the separate A4 instance after ours-gpu (`bl_job_ours.sh`). The pull verifier and `analyze.py` find it there. Its latency comes from that instance's machine, which the cost table names per row.

### A7 (2026-10-16, after run 3's host went offline)

- **What happened.** Run 3's host (machine 16346) went offline around 15:06Z, partway through minicheck-7b's subset run: SSH timed out and vast showed the instance as `offline`.
- **What was pulled.** Every other completed model (seven, platt plus subset) had already been pulled and passes `check_rows`. Also pulled: minicheck platt 300/300 and subset 214/750.
- **Teardown.** I stopped the monitor by PID and destroyed the instance, confirmed not listed. Cost $0.72; study total about $0.92. The only remote-only data lost was minicheck subset rows 215–750 and the late logs.
- **Re-run.** minicheck-7b re-runs **in full** (platt plus subset) on the follow-up instance, so all its rows and latencies come from one machine. The job reuses the same environment steps as `bl_job.sh` (A2/A3). Run 3's 214 partial rows are kept and reported only as a cross-machine reproducibility check.
- **Offer selection** excludes machine 16346.
- **Operator cap.** "5 cap" is read as a $5 study total. A local guard (`cost_guard5.sh`, `LIMIT=3.50` for this instance) stops the remote job if needed; the monitor still pulls, verifies and destroys.
