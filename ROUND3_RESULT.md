# bitjudge round 3: LoRA (2 layers) + 8.3K more teacher labels (hybrid Kaggle + vast.ai)

**Date:** 2026-10-09 · **Pre-registration:** [`FOLLOWUP_R3_BRIEF.md`](FOLLOWUP_R3_BRIEF.md) + addendum R3-A (hashes in `groundbench/PREREG.sha256`) · **Primary result: the corrected run 2** (§0; amendments R3-B and R3-C; metrics `results/round3b_metrics.json`; run `vast/runs/20261009T035518Z_real`, vast.ai instance 54961481, 1× RTX 4090). Run 1 (`results/round3_metrics.json`, instance 54921568) is kept below as compromised.

## 0. Corrected run 2: PRIMARY RESULT

### Verdict (pre-registered decision table, applied mechanically): ANOMALY. The ternary arm passes the gate and the fp control fails, so Q2 is NOT answered.

| arm: LoRA r16 on 2 layers above d* + head, seed 0 | **gate: RAGTruth-val AUROC ≥ 0.85** | seed 1 (descriptive) | RAGTruth test F1 | AUROC | ECE | Brier |
|---|---|---|---|---|---|---|
| ternary: BitNet 2B4T | **0.853: PASS** | 0.871 | 0.717 | 0.857 | **0.010** | 0.142 |
| control: Qwen2.5-1.5B | **0.843: FAIL** | 0.826 | 0.730 | 0.869 | 0.042 | 0.137 |
| *run 1 (compromised): ternary / control* | *0.832 / 0.742* | | *0.707 / 0.603* | *0.849 / 0.777* | *0.020 / 0.070* | |
| *teacher (27B + Platt)* | *0.921* | | *0.799* | *0.916* | *0.018* | *0.107* |

**Read this verdict narrowly. Both arms sit within sampling noise of the threshold:**
- **Gate AUROC is noisy on val n = 300** (130 hallucinated). 95% bootstrap CIs: ternary [0.807, 0.896], control [0.795, 0.888]. Paired difference, ternary − control: +0.010 [−0.019, +0.038].
- **The pass/fail split is 0.003 above and 0.007 below 0.85.** It does not show the ternary body is more capable than the fp control. On test, the control is slightly *better* on AUROC: Δ(t − c) −0.012 [−0.021, −0.003].
- **Seed 1 shows the same ordering** (0.871 vs 0.826), but the gate is pre-registered on seed 0.

**Descriptive only, NOT a Q2 result (Q2 is unanswered under the table).**
- **ΔECE (ternary − fp) on RAGTruth test = −0.031, CI95 [−0.043, −0.006]** (cluster bootstrap over sources). The upper bound is below the +0.02 margin.
- **Most of that gap is an offset in the average prediction, not a deep calibration difference:**
  - The control's mean P(hallucinated) is 0.414 and the ternary's is 0.382; the true test rate is 0.349.
  - After the exploratory per-student Platt fit (on the platt slice), test ECE is 0.018 (ternary) vs 0.024 (control).
- **What it does support:** across three rounds, no result suggests ternarisation *hurts* this student's calibration.
- **Per task, test F1** (ternary / control):
  - QA 0.617 / 0.605
  - Summary 0.483 / 0.509
  - Data2txt 0.818 / 0.841
- **GROUNDBENCH heldout (secondary):** accuracy 0.374 / 0.384, both poor (task-format mismatch, as in earlier rounds).

### How the run was executed
**Amendment R3-B (stopping rule):** train until val KL plateaus (patience 1), then +1 h of wall time. Best checkpoint by val KL; warm-up then constant LR. **Amendment R3-C (live, 04:18Z):** wall caps removed.

| seed | plateau epoch | stop reason | best epoch (val KL) | epochs run |
|---|---|---|---|---|
| control s0 | 5 | **cap_bound at 06:46:32Z** → continued → plateau_plus_1h | 6 (0.2143) | 8 + partial 9 |
| control s1 | 2 | plateau_plus_1h | 3 (0.2574) | 4 + partial 5 |
| ternary s0 | 5 | plateau_plus_1h | 4 (0.2188) | 7 + partial 8 |
| ternary s1 | 4 | plateau_plus_1h | 6 (0.2212) | 6 + partial 7 |

**Control seed 0 was interrupted by the 3 h cap and then continued (disclosed).**
- **Why the cap bound.** The control processes were started before R3-C and held their 3 h deadline in memory. They could not be changed without restarting the job.
- **The operator chose option (a):** do not kill the healthy run; continue any capped seed afterwards, uncapped. The procedure was fixed and hashed in `PREREG.sha256` *before* the cap bound:
  - **Mechanically continuous resume:** same epoch, step 250, same data order, optimiser state and LR.
  - **The interruption gap is excluded from the +1 h window.**
  - **The cap-time evaluation is excluded from plateau detection.**
- **Timing.** Seed 0 stopped 9.8 min short of plateau + 1 h. The continuation ran after the ternary arm (two Qwen seeds already used 22.7 / 24 GB, so the GPU could not be shared). It covered exactly those 9.8 min (840 steps), then stopped on plateau_plus_1h.
- **The continuation changed nothing that was selected.** Best checkpoint (epoch 6), gate (0.8429), selection and predictions are identical to the capped snapshot, which is kept in `out/qwen_capbound/`.
- **Equal treatment holds at the level that matters:** every seed of both arms ended under the same plateau + 1 h rule. The ternary arm's 4.5 h deadline would not have bound either: training ended 10:48:41Z, against an effective cap of 11:10Z.

**Caveat on the stopping rule:** patience 1 is noisy here. Two of four seeds hit their best epoch *after* declaring a plateau (control s0 at 6 after plateau 5; ternary s1 at 6 after plateau 4), so the +1 h window did real work. This affects both arms alike.

### Cost (corrected run)
- **Instance 54961481:** 03:55:20 → 11:37:31Z, **7 h 42 min, about $3.32** at $0.431/h.
- **Destroy-after-pull:** final pull 11:37:24Z, destroyed 11:37:31Z, 0 instances listed afterwards.
- **Round-3 vast total: about $4.91**, with no Kaggle GPU hours (teacher labels reused).

### Not claimed
- That ternarisation preserves calibration: Q2 is unanswered.
- That BitNet is more capable than the fp control: the gate difference is within noise.
- Any "first small grounding judge" claim.

---

## Run 1 (compromised; superseded by §0)
### Run 1 verdict
**Mechanically NEGATIVE: both arms fail the gate (ternary 0.832, control 0.742; threshold 0.85), so Q2 is not answered. BUT the run was compromised by two bugs of mine, and the comparison is not the pre-registered one.** I recommend a corrected rerun (§4) before anything is concluded.

| arm: LoRA r16 on 2 layers above d* + head, seed 0 | **gate: RAGTruth-val AUROC ≥ 0.85** | seed 1 | RAGTruth test F1 | AUROC | ECE | Brier |
|---|---|---|---|---|---|---|
| ternary: BitNet 2B4T (d* = 15, layers 16–17) | **0.832: FAIL** | 0.829 | **0.707** | **0.849** | **0.020** | 0.146 |
| control: Qwen2.5-1.5B (d* = 21, layers 22–23) | **0.742: FAIL** | 0.761 | 0.603 | 0.777 | 0.070 | 0.187 |
| *round 2 frozen: ternary / control* | *0.755 / 0.787* | | *0.601 / 0.639* | *0.764 / 0.791* | *0.025 / 0.025* | |
| *teacher (27B + Platt)* | *0.921* | | *0.799* | *0.916* | *0.018* | *0.107* |

## 1. What went wrong (found in adversarial review of the logs, before writing this)
**Bug 1: the in-run budget rule double-counted GPU sharing.**
- **What happened.** The rule multiplied the measured step time by `concurrency = 2`. That time was *measured while both seeds were already sharing the 4090*, so every epoch was projected at **2× its real cost**.
- **Effects:**
  - **Control:** the rule fired `prefix_subsample`: 2 epochs on 11,888 items. Seed 0 then early-stopped at epoch 1 (val KL 0.3136 → 0.3205). That is about **1.5K effective optimiser steps**, against about **7.5K** for the *frozen* control in round 2. This is why LoRA appears to make the control *worse* (val KL 0.314 vs round-2 frozen 0.255).
  - **Ternary:** cut from 4 to **3 epochs** (it had time for 4), with val KL still falling at epoch 3 (0.2297 → 0.2281).
- **Consequence:** the arms were **not trained equally** (16,000 × 3 vs 11,888 × ~1 effective). This violates the brief's equal-treatment requirement, so the ternary-vs-fp deltas below are **not interpretable** as the effect of ternarisation.
- **Contributing:** the control arm's per-arm wall budget (1.5 h) was set too tight in `r3_job.sh`.

**Bug 2: the watchdog was inactive during the job.**
- **What happened.** `ssh … "nohup … &"` in `vast_r3.sh` did not return until the remote job finished, so the driver logged "job started" at 01:25Z, when the job *ended*.
- **Effects:**
  - The **5-minute pull of checkpoints and logs, and the wall-cap check, never ran during the 3-hour job.**
  - A host failure would have cost the whole run, not minutes, against Shubham's checkpoint rule.
  - The **destroy-after-pull still worked**: the instance existed 22:21 → 01:48Z (3 h 27 min, about **$1.41**), was destroyed, and showed 0 instances afterwards. Nothing idled.

**Labels:**
- Kaggle session r3a hit its 5.6 h cap at 3,884 of 4,370; r3b completed all 4,370.
- The pool was 9,998 + **8,254** new = 18,252, of which K = 16,000 were used, as pre-registered.

## 2. What the run does show (descriptive; the bugs above limit what it supports)
- **The ternary arm with LoRA nearly reaches the gate, and is stable across seeds** (0.832 / 0.829).
  - On RAGTruth test: F1 0.707, AUROC 0.849, ECE 0.020 (teacher 0.018).
  - Summaries improved most: F1 0.10 → **0.38**. QA 0.41 → 0.63, Data2txt 0.79 → 0.82.
  - This is the first student to clearly beat the task-prior baseline (F1 0.628) and approach the response-level literature (about 0.79 F1).
- **Even under-trained, LoRA plus the extra labels lifted the ternary arm** from round 2's frozen 0.755 to 0.832 on the gate. The 8.3K extra labels and LoRA are confounded here.
- **The control arm's result is not informative** (bug 1). Ternary − fp: ΔECE −0.050 [−0.066, −0.031], ΔAUROC +0.072 [+0.059, +0.088]. These reflect **unequal training**, and must not be read as "ternary is better".
- **Exploratory:** student Platt on the platt slice gives test ECE 0.016 (ternary) and 0.028 (control).

## 3. Cost record (round 3)

| item | resource | outcome |
|---|---|---|
| Kaggle teacher labels | 2 sessions × ~5.6 h ≈ **11.2 GPU-h** | 8,254 / 8,740 labels |
| vast smoke 1 (inst 54885368) | ~$0.09 | control OK; BitNet load failure found (torch.compile in the pytorch:2.6 runtime image) → fixed with eager mode, verified bit-identical |
| vast smoke 2 (inst 54887040) | ~$0.09 | ternary OK |
| vast real (inst 54921568) | ~**$1.41** (3 h 27 min) | completed; bugs 1–2 |
| **total vast** | **≈ $1.59** | every instance destroyed and verified |

## 4. Recommendation: a corrected rerun (needs a go; it is a post-hoc decision and must be reported as such)
- **Fixes,** small and mechanical:
  1. Remove the concurrency multiplier, since the step time is already measured under sharing.
  2. Size the per-arm wall budgets from the measured 4090 rates. Ternary: cache 30 min + 4 × 29 min ≈ 2.5 h → cap 3.2 h. Control: 4 × 23 min + 10 min ≈ 1.7 h → cap 2.2 h.
  3. Detach the remote job properly (`ssh -f`, `setsid … < /dev/null`), so the 5-minute pulls and wall cap run, with a check that the first pull arrives.
- **Recipe unchanged:** 16K items, 4 epochs max, early stopping, T = 1, seeds 0 and 1, identical for both arms. The teacher labels are reused, so there is **no Kaggle cost**.
- **Estimated cost:** about 4.5 h on one 4090, **about $1.9**.
- **Disclosure:** the rerun decision is being made *after* seeing a near-pass (0.832). It is justified because the procedure was not executed as pre-registered, not by the outcome. Both runs will be reported; the corrected run is the primary result.
