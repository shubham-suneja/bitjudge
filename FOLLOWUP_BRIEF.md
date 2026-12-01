# bitjudge round 2: matched full-precision control + train-to-convergence (PRE-REGISTERED PLAN)

**Status: planning only. Nothing launched. Awaiting Shubham's go.**
**Written:** 2026-10-04, before any round-2 computation. Hashed with a timestamp in `groundbench/PREREG.sha256`.
**Earliest start:** after the Kaggle weekly quota reset on Sat 2026-10-10 (30 GPU-h).
**Budget:** about 9–10.5 GPU-h; hard cap 11 h.

## 0. Why
LANEA_RESULT left the headline question unanswered. The frozen-BitNet student never learned the teacher's function: on RAGTruth it behaved like a task-type prior (val AUROC 0.707, test AUROC 0.745). There was also no full-precision control body, so even a learned student could not have isolated *ternarisation*. Round 2 fixes both gaps, reusing every teacher label already paid for (17.5 GPU-h).

## 1. Questions (in order; Q2 is interpreted only if Q1 passes)
- **Q1, learnability.** Can a distilled head on a *frozen* body reach **RAGTruth-val AUROC ≥ 0.85**? This is asked separately for the ternary body and for a capability-matched full-precision body. Reference: the teacher scores 0.921 on the same 300 items; v4 scored 0.707.
- **Q2, calibration survival.** Conditional on Q1, is the ternary student's calibration on RAGTruth test worse than the full-precision student's, both distilled from the identical teacher?

## 2. Design: everything identical except the body

| | ternary arm | full-precision control arm |
|---|---|---|
| body (frozen) | `microsoft/bitnet-b1.58-2B-4T` (packed W1.58A8; transformers AutoBitLinear; **fp32 activations**, since fp16 is non-finite, see LANEA §6) | **`Qwen/Qwen2.5-1.5B-Instruct`** (Apache-2.0), bf16 weights run in fp16 or fp32 |
| why this control | n/a | the BitNet 2B4T report's own head-to-head full-precision peer (its Table 2: bf16 instruct average 55.72 vs BitNet 55.01). Capability-matched by the authors' standard, and instruction-tuned like the BitNet release |
| hidden size / layers | 2560 / 30 | 1536 / 28 |
| feature depths cached (one forward pass) | layers 15, 23, 30 (final, post-norm) | layers 14, 21, 28 (final, post-norm) at the same relative depths (50% / 75% / 100%) |
| head | Clef `JointSchemaHead`, width 1024, 2 routing + 4 decoder layers, 16 heads, FF 4096; `hidden_size` set to the body's | same |
| data | `kaggle/student_dataset` unchanged: st_train 9,998 / st_val 493 / st_eval_rt 2,700 / st_eval_gb 412 | same files |
| teacher targets | unchanged: Clef-27B nf4 + frozen 4-class recalibration (`teacher/recal_27b.json`) / frozen Platt (`teacher/platt_27b_ragtruth.json`) | same |
| optimiser | AdamW, lr 2e-4, wd 0.01, batch 8, grad clip 1.0, seed 0 | same |

**Body dtype rule** (carried over from addendum B): fp16 only if, on 50 train items, fp16 and fp32 hidden states agree with minimum cosine > 0.995 **and** no output is non-finite; otherwise fp32. BitNet is already known to need fp32, so its check is skipped. The Qwen arm runs the check.

**Embedding table for the head's lexical option vectors:** each body's own input embeddings. Qwen2.5-1.5B ties them to its LM head, as BitNet does.

## 3. Training to convergence (both arms, identical procedure)
1. **Stage L, layer selection.**
   - Train one head per cached depth at T = 1 for **2 epochs**: cosine schedule, 6% warm-up.
   - Select the depth with the lowest **val KL-to-teacher** (T = 1, all 493 val items).
   - No gold labels and no test data are used.
2. **Stage C, convergence.** On the selected depth, train fresh heads at T ∈ {1, 2} (one per GPU):
   - **up to 6 epochs**, cosine schedule over 6 epochs, 6% warm-up;
   - early stopping on val KL with patience 2, keeping the best-epoch weights.
3. **Selection.** Among the Stage C heads, choose the minimum val KL. This is the arm's student.

The arm's student is frozen **before** any gate or test evaluation is computed. Every stage writes its val KL to `selection.json`.

## 4. Gate (Q1): computed once per arm, after selection, before test is opened
- **Measure:** AUROC on the RAGTruth **val** slice (300 train-split responses, gold labels, sources disjoint from training and test). The score is p(true) for the DI question.
- **PASS ⇔ AUROC ≥ 0.85.**

| ternary | control | interpretation (fixed now) |
|---|---|---|
| PASS | PASS | Q2 is answered (§5) |
| FAIL | PASS | **headline:** at this budget a frozen ternary body cannot support a distilled grounding judge where a capability-matched fp body can. A capability result, not a calibration result. Q2 not answered |
| PASS | FAIL | report as an anomaly; Q2 not answered |
| FAIL | FAIL | report negative: frozen-feature distillation is insufficient for both bodies. Q2 not answered. **No LoRA / unfreezing without a new go-ahead** |

Test-set metrics are still computed for both arms in every case, as descriptive results, but they are read only as above.

## 5. Primary estimand (Q2), RAGTruth test (2,700; Decision Index protocol)
- **Estimand:** **ΔECE = ECE(ternary student) − ECE(fp student).** Same 15-bin binary ECE as `ragtruth/score_rt.py`. Paired cluster bootstrap over the 450 test source documents, 2,000 resamples, seed 20261003.
- **Pre-registered non-inferiority margin: 0.02.**

| result | conclusion |
|---|---|
| 95% CI upper bound of ΔECE ≤ +0.02 | **calibration survives ternarisation** at this scale |
| 95% CI lower bound > 0 | **calibration degrades** under ternarisation |
| otherwise | **inconclusive**; report the CI |

**Co-reported:**
- ΔBrier and ΔAUROC (ternary minus fp), same bootstrap;
- each student's ECE gap to the teacher's Platt target (0.018);
- per-task results.

**Exploratory, labelled as such:**
- a 2-parameter Platt fit for each student on the RAGTruth **platt** slice, then ECE on test. This asks whether any calibration loss is recoverable cheaply;
- GROUNDBENCH heldout 4-way results for both arms (secondary eval);
- reliability diagrams.

## 6. Budget (measured rates from round 1; 2 sessions run concurrently, as Kaggle allows 2)

| session | content | estimate | hard cap |
|---|---|---|---|
| **R2-T** (ternary) | load 0.1 + feature cache 13.6K items × 3 depths at 1.6 s/item/GPU (fp32, measured) ≈ 3.2 + Stage L (3 depths × 2 epochs; 820 s/epoch/GPU measured) ≈ 0.9 + Stage C (≤ 6 epochs, 2 GPUs) ≤ 1.4 + predict 0.2 | **≈ 5.8 h** | 6.5 h |
| **R2-F** (control) | load 0.1 + cache ≈ 0.4 h if fp16 passes (≈ 1.9 h if fp32; estimated from FLOPs, not measured) + Stage L 0.9 + Stage C ≤ 1.4 + predict 0.2 | **≈ 3.0–4.5 h** | 5.0 h |
| **total** | | **≈ 8.8–10.3 h** | **11 h** |

**Rules if a cap binds** (priority order, fixed now):
1. Drop the 50%-depth layer from Stage L.
2. Shorten Stage C's maximum to 5 epochs.
3. Apply addendum B's uniform train-subsample rule. The number used is reported, and **both arms use the same subsample**: the ternary arm's cached item list is applied to the control arm.

**Storage.** Three depths × 13.6K items × ~1.1K tokens in fp16 come to about 230 GB (BitNet) / 140 GB (Qwen) on `/kaggle/tmp` (1.1 TB free, measured). Features cannot persist across sessions, which is why caching and training share one session.

## 7. Code changes required (none made yet; to be done and CPU-smoke-tested before launch)
1. `student.py`: body-agnostic loader (BitNet or Qwen) with `output_hidden_states`. Cache a configurable list of layer indices. `HEAD_CFG.hidden_size` comes from the body config.
2. `run_student.py`:
   - multi-depth cache;
   - stage L / stage C with cosine schedule and early stopping;
   - an option to read an explicit train-item list, for equal subsampling across arms;
   - the absolute cache deadline (already fixed);
   - a gate computation step that writes `gate.json` *before* `predict` touches the test sets.
3. `make_student_notebook.py`: one notebook per arm, each with its own kernel slug and hard cap. Python-literal CFG, with every load-bearing setting asserted in the first cell (KAGGLE_RESULT gotchas).
4. `eval_round2.py`: per-arm metrics, the ΔECE bootstrap with the §5 decision table applied mechanically, and the gate readout.
5. **Local CPU smoke** of both arms on 8 items, covering every stage and the gate path, before any push. Lessons from round 1: v1–v3 cost 1.8 GPU-h on bugs a fuller smoke would have caught.

## 8. Fixed and not up for change in round 2
Teacher, teacher recalibration and Platt parameters, all teacher labels, data files and splits, the RAGTruth protocol, the GROUNDBENCH heldout split, and the bootstrap settings. **RAGTruth test and GROUNDBENCH heldout_test are opened once per arm, after the gate.**

## 9. Claims discipline (amendment §4)
- **If Q2 is answered,** the claim is narrow: *"for distilled frozen-body grounding judges at ~2B scale, ternary (BitNet b1.58) vs capability-matched full precision (Qwen2.5-1.5B) changes RAGTruth calibration by ΔECE = x [CI]."*
- **If only Q1 is answered,** we report the capability gap.
- **We never claim** "first small grounding judge", or anything about bodies, sizes or training regimes we did not run (e.g. LoRA, full fine-tuning).

## 10. Known risks
- **Weak frozen features.** Even full-precision frozen features may not reach 0.85. That gives the FAIL/FAIL row, which is still a publishable negative about frozen-feature distillation. A fine-tuning round would need a separate brief and budget.
- **Prior/style confound.** Qwen2.5-1.5B was pretrained on 18T tokens versus BitNet's 4T, with a different data mix. The control matches benchmark capability, not training data. This is stated as a limitation, not hidden.
- **Skewed 4-way targets.** The recalibrated 4-way verdict flags 59% of clean RAGTruth sentences, so the 4-way targets stay skewed. They are kept for comparability with round 1 and evaluated only as secondary.
- **Qwen fp16 on T4.** If its fp16 is also non-finite, its arm runs in fp32 (≈ +1.5 h, already inside the 11 h cap).

## Addendum R2-A (2026-10-07 ~19:40Z): launch-1 failure and the storage redesign (written BEFORE any relaunch)
**What happened.** Launch 1 started at 2026-10-07 18:33Z (operator GO).
- **Control arm:** killed silently by Kaggle at about 43 min, with no traceback. It was mid-train-caching with an estimated **~95 GB** of three-depth fp16 features in `/kaggle/tmp`.
- **Ternary arm:** on course to exceed the same volume within its first ~2,600 train items. **I deleted it at about 45 min**, before any outputs existed, to stop the quota burn.
- **Cost:** about 1.5 GPU-h, no results.

**Cause: a Kaggle temp-disk quota**, between ~69 GB (round-1 v4 survived about 69 GB) and ~95 GB. `statvfs` reports 1.1 TB free, so the free-space check in the brief's §6 could not see it. Caching three depths for all ~13.6K items (about 230 GB ternary / 140 GB control) could never have fit. This is a planning error on my part.

**Changes.** All apply identically to both arms, and nothing else changes: teacher, targets, data, splits, head, optimiser, T values, gate, estimand, margin and evaluation are as pre-registered.
1. **Two-phase caching.**
   - **Phase A:** val (493) + the **first 2,500 items of the seeded train order** at all three depths.
   - **Stage L** then runs on that subsample instead of the full train set. Only the depth *ranking* is needed; 2 epochs, T = 1, as before.
   - **prune:** non-selected depths are deleted.
   - **Phase B:** eval sets (rt / gb / platt) + the remaining train items at the **selected depth only**.
   - **Stage C** trains on all cached train items at that depth, as before.
2. **float8 (e4m3) feature storage** instead of fp16, applied to the per-token RMS-normalised features, which the head's LayerNorm makes scale-free. Measured on the round-2 smoke caches, both arms and all depths: minimum per-token cosine to fp16 ≥ 0.9991, mean relative error 2.6%, max |x| ≈ 31 against an e4m3 range of 448. The perturbation is identical across arms.
3. **Disk guard: 55 GB.** Phase-B train caching stops once the guard is reached; same mechanism as the time deadline (brief §6 rule 3). Projected peaks are about **37 GB** (ternary) and **22 GB** (control).
4. **Rule-1 timing** now includes the projected Phase-B caching time, using the per-arm caching rates measured in launch 1: ternary 1.6 s/item/GPU fp32; control about 0.4 s/item/GPU fp16. The control arm's fp16 agreement check passed in launch 1 (min cosine 0.99999, 0 non-finite) and is re-run as specified.

**Projected relaunch time:**

| arm | estimate | cap |
|---|---|---|
| ternary | ≈ 5.0 h | 6.5 h (unchanged) |
| control | ≈ 2.8 h | 5.0 h (unchanged) |

Week total including launch 1 is about 9.3 h.
