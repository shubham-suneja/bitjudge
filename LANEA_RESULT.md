# bitjudge Lane A result: a BitNet-bodied System One grounding judge

**Date:** 2026-10-04 · **Pre-registration:** [`PHASE3_PREREG.md`](PHASE3_PREREG.md) (addenda A–C; SHA-256 hashes with timestamps in `groundbench/PREREG.sha256`) · **Metrics:** `results/lanea_metrics.json`

## TL;DR
1. **The teacher works and reproduces its published number.** Clef-27B, 4-bit on 2×T4, scores **F1 0.803 [0.780–0.823]** on the full RAGTruth test set under the Decision Index protocol. Cloudflare's self-reported figure is 79.4. After a frozen Platt fit (trained on a separate RAGTruth-train slice), ECE is **0.018**.
2. **The student failed to learn the task, so the headline question is unanswered.** The student is a frozen BitNet b1.58 2B4T body plus a distilled Clef-style joint head.
   - RAGTruth: F1 **0.624**, AUROC 0.745, ECE **0.101**.
   - Diagnostics show it is close to a **task-type prior**. A predictor that only outputs each task's base rate scores F1 0.628 / AUROC 0.728.
   - Its 4-way verdict head is near-constant and worse than a constant predictor on GROUNDBENCH (accuracy 0.224).
3. **Read the calibration drop as inconclusive, not as "calibration doesn't survive ternarisation".** The pre-registered comparison shows calibration *did not survive this distillation* (ΔECE +0.083 [+0.059, +0.098]). But the student never learned the teacher's function, and there was no full-precision frozen-body control. The ECE gap therefore says nothing yet about ternarisation specifically.
4. **Engineering results that stand.**
   - The transformers BitNet path **overflows in fp16** (50/50 inputs non-finite on T4), so fp32 activations are required.
   - On a Ryzen 5 3600, the student body prefills a 1,024-token input in **6.1–6.5 s** (bitnet.cpp I2_S / llama.cpp TQ2_0, about 2.1× faster than f16), with a 0.8–1.2 GB model file. The head adds 109 ms.

## 1. Headline: RAGTruth test (2,700 responses; Decision Index 0.2.1 benchmark 59 protocol, reproduced exactly)

| model | F1 (halluc.) | BAcc | AUROC | ECE | Brier |
|---|---|---|---|---|---|
| Clef-27B nf4, raw (teacher) | **0.803** [0.780–0.823] | 0.852 | 0.916 | 0.043 | 0.111 |
| Clef-27B + frozen Platt (**distillation target**) | 0.799 | 0.846 | 0.916 | **0.018** | 0.107 |
| **Student** (BitNet 2B4T frozen + head, T = 1) | **0.624** | 0.701 | 0.745 | **0.101** | 0.198 |
| task-prior-only predictor (diagnostic) | 0.628 | — | 0.728 | — | — |
| always "hallucinated" (Decision Index chance) | 0.518 | 0.5 | 0.5 | — | — |

**Paired delta, student minus target** (cluster bootstrap over 450 source documents):

| metric | Δ | 95% CI |
|---|---|---|
| F1 | −0.175 | [−0.204, −0.148] |
| AUROC | −0.171 | [−0.194, −0.151] |
| **ECE** | **+0.083** | **[+0.059, +0.098]** |
| Brier | +0.091 | [+0.082, +0.099] |

Student–target argmax agreement is 0.70, and mean KL is 0.23.

**Per task, student vs teacher:**

| task | student F1 | within-task AUROC (student / teacher) | base rate |
|---|---|---|---|
| Data2txt | 0.78 | 0.64 / 0.90 | 0.64 |
| QA | 0.43 | 0.71 / 0.94 | 0.18 |
| Summary | **0.00** | 0.55 / 0.93 | 0.23 |

The student never predicts "hallucinated" for summaries. Most of its overall AUROC comes from knowing which task it is looking at. QA is the only task with a clear content signal.

**Context, not head-to-head** (the units differ):

| system | RAGTruth result | unit |
|---|---|---|
| RAGTruth paper, fine-tuned Llama-2-13B | 78.7 F1 | response level |
| LettuceDetect-large | 79.22 F1 | response level |
| Bespoke-MiniCheck-7B | 84.0 BAcc | **claim level**, not comparable |

The teacher sits with the response-level systems. The student does not.

## 2. Secondary: GROUNDBENCH heldout_test (219; teacher = Clef-27B + frozen 4-class recalibration)

| | accuracy | macro-F1 | ECE | Brier | weakened recall |
|---|---|---|---|---|---|
| teacher | 0.849 | 0.851 | 0.046 | 0.218 | 0.845 |
| student | **0.224** | 0.103 | 0.308 | 0.890 | 0.028 |

- **The student's 4-way head is effectively constant.** Mean probabilities over G/W/U/C are 0.53/0.28/0.05/0.14, with a per-class std of about 0.03. It says "grounded" for 406 of 412 GROUNDBENCH cases.
- **It is worse than a constant predictor on GROUNDBENCH dev.** Val KL is 1.355 for the student against 1.038 for the constant-marginal predictor.
- **Real bitdram cases:** the student gets 12 of 23, the teacher 15 of 23. The student's score is entirely the "grounded" base rate.

## 3. Why the student failed (diagnosis; not pre-registered)
1. **Undertrained.**
   - About 9,585 items over ~2 epochs; the third epoch was cut by the session hard stop.
   - The OneCycle learning-rate schedule never reached its annealing phase.
   - Train KD barely moved (0.274 → 0.251 at T = 1).

   The T sweep covered only {1, 2}: T = 3 and 4 received zero steps within the budget, as addendum B anticipated.
2. **The setting is hard.** Only a head is trained on top of frozen *final-layer* features of a base language model. Clef's own head sits on a backbone that was **post-trained jointly** with it. MiniCheck-style judges fine-tune the whole model. Whether BitNet's frozen final-layer states encode claim–source consistency at all is untested. Intermediate layers, or LoRA on the top layers, are the obvious next probes.
3. **The 4-way targets were skewed by the teacher.** The GROUNDBENCH-fit recalibration flags 59% of gold-clean RAGTruth-train sentences as not grounded (teacher-label audit: AUROC 0.868 vs gold spans). The resulting soft targets are noisy on the 4-way question, though not on the RAGTruth binary question.
4. **There was no control body.** No full-precision frozen body of similar size was run, so *ternarisation* cannot be separated from *frozen-feature distillation*. This was a design gap in PHASE3_PREREG, not something the budget cut.

## 4. What it would take to answer "does calibration survive ternarisation?"
1. **A matched control.** The same head and training on a **full-precision** frozen body of similar size, e.g. a 2–3B fp16 Llama/Qwen. The calibration question is then the difference in Δ between ternary and full-precision bodies.
2. **A student that actually learns.** Train to convergence with a completed schedule and at least 3 epochs. Try intermediate-layer features, or LoRA on the top 4 BitNet layers. Gate the calibration comparison on the student reaching, say, AUROC ≥ 0.85 on RAGTruth val; otherwise the comparison is meaningless, as it was here.
3. **Reuse the expensive parts.** Feature caching dominates cost: 1.6 s per item per T4 in fp32. Caching once, at about 3 GPU-h for the 10K pairs, then reusing the features across temperatures, layers and heads makes (1) and (2) affordable. The teacher labels (17.5 GPU-h) are already paid for and reusable.

Estimated cost for (1) + (2): about 8–10 GPU-h, i.e. one fresh weekly quota.

## 5. Claims discipline (amendment §4)
We do **not** claim a first small grounding judge; Bespoke-MiniCheck and MiniCheck already showed small distilled judges work. This run offers **no evidence** yet for our intended contributions, namely calibration survival onto a ternary body, and a typed and calibrated System One output that is useful at 2B. What it does contribute is an independent reproduction of Clef-27B's RAGTruth number, the fp16 overflow finding, CPU latency figures for the ternary body, and a clear negative: frozen final-layer BitNet features plus a distilled head, at this budget, learn little beyond task priors.

## 6. Engineering facts
- **fp16 overflow.** Running BitNet b1.58 2B4T through transformers `AutoBitLinear` (packed ternary weights, offline mode) gives non-finite hidden states in **fp16 on T4 for 50 of 50 inputs**, and on CPU too. Activations must be fp32 (or bf16, which the T4 does not support natively).
- **CPU latency** (`latency/LATENCY.md`, Ryzen 5 3600, 1,024-token prefill):

| engine | time | model size |
|---|---|---|
| bitnet.cpp I2_S | 6.15 s | 1.19 GB |
| llama.cpp TQ2_0 | 6.46 s | 0.82 GB |
| f16 | 13.5 s | 4.8 GB |
| head (112M, fp32 PyTorch) | 0.11 s | |

  llama.cpp needed a local patch (sub-norms, relu²), saved as `latency/llama.cpp-local-patch.diff`.
- **Teacher on Kaggle.** Clef-27B runs on 2×T4 in bitsandbytes nf4 with fp16 compute at 2.8–5.9 s per case. Fidelity of nf4 against fp32, checked with flash on 40 cases: 97.5% argmax agreement, mean |Δp| 0.019.

## 7. Deviations from the pre-registration (all logged before results were read)

| item | planned | actual | where logged |
|---|---|---|---|
| flash RAGTruth cross-check | run | dropped (budget) | addendum B |
| T sweep | {1, 2, 3, 4} | {1, 2}; T = 3, 4 got 0 steps | budget rule, addendum B |
| train items | 9,998 | 9,585 (96%), uniform-subsample rule | addendum B |
| epochs | 3 | about 2.05 (hard stop) | session cap, addendum C |
| body dtype | fp16 if it agrees | fp32 (fp16 non-finite) | addendum B rule |
| GPU budget | about 20 h | about 24.0 h of the 30 h quota | operator approved, 2026-10-04 |

## 8. GPU accounting (Kaggle 2×T4, week of 2026-10-03)

| run | GPU-h | outcome |
|---|---|---|
| probe B (27B on dev) + v1 typo | 0.43 | probe gate FAIL; A′ chosen post hoc |
| heldout validation | 0.41 | PROCEED |
| claim labels (5,000) | 7.64 | done |
| RAGTruth + DI labels (8,298) | 9.83 | done; teacher headline |
| flash cross-check | ~0.04 | cancelled (budget) |
| student v1–v3 | ~1.83 | **failed: my bugs** (missing dir; OOM; cache-budget bug cost 1.73 h) |
| student v4 | 3.83 | completed; student undertrained |
| **total** | **~24.0** | |
