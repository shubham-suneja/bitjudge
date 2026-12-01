# bitjudge round 2: frozen ternary vs matched full-precision body

**Date:** 2026-10-08 · **Pre-registration:** [`FOLLOWUP_BRIEF.md`](FOLLOWUP_BRIEF.md) + addendum R2-A (SHA-256 hashes with timestamps in `groundbench/PREREG.sha256`, written before each launch) · **Metrics:** `results/round2_metrics.json` · **Kernels:** `bitjudge-r2-ternary`, `bitjudge-r2-control` (launch 2, 2026-10-08 04:26Z)

## Verdict (pre-registered decision table, applied mechanically)
**NEGATIVE: both arms fail the Q1 gate. Q2 (does calibration survive ternarisation?) is not answered.**

| arm (frozen body + distilled Clef-style head) | selected | **gate: RAGTruth-val AUROC ≥ 0.85** (n = 300, gold) |
|---|---|---|
| ternary: BitNet b1.58 2B4T (fp32 activations) | depth 15 (50%), T = 1 | **0.755: FAIL** |
| control: Qwen2.5-1.5B-Instruct (fp16) | depth 21 (75%), T = 1 | **0.787: FAIL** |
| *reference: teacher (Clef-27B nf4)* | — | *0.921* |
| *reference: round-1 student (BitNet, final layer, undertrained)* | — | *0.707* |

`eval_round2.py` re-verified both gate values from the saved val predictions; they match exactly. Under FOLLOWUP_BRIEF §4 (FAIL/FAIL row), the outcome is a negative about **frozen-feature distillation for both bodies**, not a statement about ternarisation. LoRA or unfreezing needs a new go-ahead.

## 1. What changed from round 1, and what it bought
Round 2 trained to convergence with cosine schedules, early stopping and the full 9,998 teacher-labelled pairs, and it chose the feature depth by validation. Both bodies picked an **intermediate layer**, not the final one.

| | RAGTruth test F1 | AUROC | within-task AUROC (QA / Summary / Data2txt) | ECE | Brier |
|---|---|---|---|---|---|
| round-1 student (BitNet, final layer) | 0.624 | 0.745 | 0.71 / 0.55 / 0.64 | 0.101 | 0.198 |
| **round-2 ternary** (BitNet, layer 15) | 0.601 | 0.764 | 0.75 / 0.59 / 0.78 | **0.025** | 0.182 |
| **round-2 control** (Qwen, layer 21) | 0.639 | 0.791 | 0.79 / 0.61 / 0.79 | **0.025** | 0.169 |
| teacher (27B + Platt, distillation target) | 0.799 | 0.916 | 0.94 / 0.93 / 0.90 | 0.018 | 0.107 |
| task-prior-only predictor | 0.628 | 0.728 | 0.5 / 0.5 / 0.5 | — | — |

- **Both students now carry real content signal**, unlike round 1. Within-task AUROC on QA and Data2txt is 0.75–0.79, against 0.5 for a prior.
- **Summaries remain the failure mode**: within-task AUROC about 0.6, F1 about 0.1. Neither student learned to verify long abstractive summaries from frozen features.
- **Both students are well calibrated**: ECE 0.025 against the teacher's 0.018, and round 1's 0.101. Their discrimination is what falls short, not their calibration.
- **GROUNDBENCH heldout (secondary, 4-way):** ternary accuracy 0.525 (weakened recall 0.76), control 0.429 (0.44). Round 1's student scored 0.224, and the teacher 0.849.

## 2. Descriptive only: ternary minus full-precision (NOT the Q2 answer; the gate failed)
Paired cluster bootstrap over the 450 RAGTruth test sources:

| metric | Δ (ternary − fp) | 95% CI |
|---|---|---|
| ECE | −0.0001 | [−0.020, +0.019] |
| Brier | +0.013 | [+0.007, +0.020] |
| AUROC | −0.028 | [−0.044, −0.014] |
| F1 | −0.037 | [−0.059, −0.018] |

The ECE interval happens to sit inside the pre-registered ±0.02 margin. **We do not claim calibration survives ternarisation.** The comparison was pre-registered as valid only between students that pass the gate, and neither did. What can be said is narrower and purely descriptive: at these (sub-gate) accuracy levels, the ternary body's student was slightly *less discriminative* (AUROC −0.028) than the capability-matched fp body's student, with indistinguishable ECE.

Exploratory (pre-registered as such): Platt-scaling each student on the platt slice changes test ECE to 0.021 (ternary) and 0.038 (control). Both students' raw calibration is already near the teacher's.

## 3. Why the gate was missed (diagnosis; not pre-registered)
1. **There is a frozen-feature ceiling.** Both bodies plateau around val AUROC 0.76–0.79, and the training curves show it. Control val KL bottomed at epoch 4, then rose. The ternary was still improving slightly at epoch 6 (0.2707 → 0.2683), so more epochs might add a little but would not close a 0.10 AUROC gap. Clef's own head is trained on top of a **post-trained** backbone; ours sit on base-model representations that were never trained for claim–source verification.
2. **Summaries are the bottleneck.** Long news articles with subtle, unsupported additions (RAGTruth Summary base rate 0.23) are where frozen features fail for both bodies (AUROC about 0.6).
3. **Only 5K of the 10K pairs are response-level RAGTruth items.** The rest are claim-level, for the 4-way verdict. RAGTruth train has 15K responses; we labelled 5K with the teacher.

## 4. Options for a round 3 (each needs a new go-ahead; none pre-registered yet)
- **(a) LoRA on the top layers of both bodies** (BitNet: adapters on its full-precision latent path, or on the head-adjacent layers), same teacher, same gate. This is the most likely to clear 0.85; MiniCheck-style judges fine-tune the body.
  - **Caution:** cached features can't be reused, so each training step runs the body forward. BitNet fp32 forward is about 1.6 s/item/T4. Roughly 15–25 GPU-h for both arms.
- **(b) More teacher labels:** the remaining about 10K RAGTruth-train responses, at about 3.4 s each on the 27B, about 10 GPU-h. Probably needed alongside (a) for the Summary weakness.
- **(c) Stop here and write up** what we have:
  - an independent reproduction of Clef-27B's RAGTruth F1 (0.803 vs 79.4);
  - the negative frozen-feature result for both ternary and fp bodies at about 2B;
  - the descriptive ternary-vs-fp delta (AUROC −0.03, calibration indistinguishable);
  - the engineering findings (fp16 overflow of BitNet's residual stream, about 1e5 at mid depth; Kaggle's hidden temp-disk quota; CPU latency 6.1–6.5 s/1K tokens).

## 5. Deviations and incidents (all logged before results were read)
- **Launch 1 (2026-10-07 18:33Z) failed: Kaggle temp-disk quota.** The control was killed at about 95 GB; I deleted the ternary at 19:17Z. About 1.5 GPU-h lost, no outputs. Fix = addendum R2-A:
  - two-phase cache, with Stage L on a 2,500-item seeded train subsample;
  - fp8 e4m3 feature storage (min cosine ≥ 0.9991 to fp16);
  - a 55 GB disk guard.

  The operator approved the relaunch of both arms.
- **Launch 2:** no budget rule fired, and both arms used all 9,998 train items.
  - Peak disk: 36.7 GB (ternary), 22.0 GB (control).
  - Wall time: ternary 299.0 min (cap 390), control 127.0 min (cap 300).
- The control's fp16 agreement check passed (min cosine 0.99999, 0 non-finite); the ternary ran fp32 as fixed.

## 6. GPU accounting, round 2 (week of the new 45 h quota; 21h03m available at launch)

| run | GPU-h | outcome |
|---|---|---|
| launch 1 control (killed at 43 min) + ternary (deleted at 45 min) | 1.47 | lost (disk quota; my planning error) |
| launch 2 ternary | 4.98 | complete; gate FAIL (0.755) |
| launch 2 control | 2.12 | complete; gate FAIL (0.787) |
| **round-2 total** | **8.57** | within the 11 h hard cap and the 8.8–10.3 h estimate |
