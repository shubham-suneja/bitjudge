# bitjudge round 4: 8 seeds per arm, a 2,974-response gate set

**Date:** 2026-10-09 · **Pre-registration:** [`ROUND4_BRIEF.md`](ROUND4_BRIEF.md) (hashed 13:32:33Z, before any training; the launch-code and monitor hashes are in `groundbench/PREREG.sha256`) · **Gate frozen:** `results/round4_gate.json`, hashed 20:37:20Z before any test metric was computed · **Metrics:** `results/round4_metrics.json` · **Runs:** `vast/runs/r4_*_real_s{0-1,2-3,4-5,6-7}` (4 vast.ai RTX 4090 instances)

## Verdict (pre-registered decision table, applied mechanically): CAPABILITY result. The full-precision control FAILS the gate and the ternary arm is BORDERLINE, so Q2 is NOT answered.

| arm (mean over 8 seeds) | **gate G: AUROC on 2,974 held-out responses** | gate result | RAGTruth test F1 | AUROC | ECE | Brier |
|---|---|---|---|---|---|---|
| ternary: BitNet b1.58 2B4T | **0.8485** [0.8325, 0.8635] | **BORDERLINE** | 0.717 | 0.860 | **0.024** | 0.141 |
| control: Qwen2.5-1.5B (fp) | **0.8316** [0.8146, 0.8469] | **FAIL** (CI upper < 0.85) | 0.701 | 0.853 | 0.039 | 0.144 |
| *teacher (27B + Platt)* | | | *0.799* | *0.916* | *0.018* | *0.107* |

- **Capability parity does not hold, and the gap favours the TERNARY arm.** ΔG (ternary − control) = **+0.017 [+0.007, +0.027]**, so its CI excludes 0 and is not inside ±0.02.
- **Every ternary seed beats the control mean,** and 7 of 8 control seeds sit below 0.84. Per-seed gate AUROC:
  - ternary: 0.852 / 0.839 / 0.853 / 0.850 / 0.842 / 0.847 / 0.858 / 0.849
  - control: 0.829 / 0.828 / 0.837 / 0.828 / 0.834 / 0.843 / 0.834 / 0.819
- **The design achieved the precision it was built for.** The gate CIs are ±0.015–0.016 (ternary ±0.0155, control ±0.0162; projected ±0.019) and the ΔG CI is ±0.010 (projected ±0.014).
- **Round 3's 0.853 / 0.843 was not noise-driven.** The ordering was real: the ternary student sits at the threshold, and the control is clearly below it.

**What the capability result does and does not mean.**
- **The control is not BitNet in full precision.** It is a different, smaller pretrained model: Qwen2.5-1.5B against BitNet's 2.4B parameters, read at a different depth (d* = 21 against 15).
- **So this does NOT show that ternarisation improves a judge.** It shows that *this* fp control is a weaker student body than BitNet 2B4T under the identical recipe. That makes it an unsuitable reference for Q2 at the pre-registered gate.

## Descriptive only (NOT a Q2 result; the decision table does not interpret Q2 here)
- **ΔECE** (ternary − control, mean over 8 seeds, RAGTruth test) = **−0.015 [−0.033, +0.002]**.
  - The upper bound is far below the +0.02 margin, so it *would* read "SURVIVES (non-inferior)" had both arms been gate-eligible. Its CI is ±0.018, tighter than the projected ±0.024.
- **Calibration is more stable across seeds in the ternary arm.** Test ECE ranges over 0.013–0.033 for ternary and **0.012–0.077** for the control (two control seeds at 0.075 and 0.077).
- **After the exploratory per-student Platt fit** (platt slice, gold): mean test ECE is 0.015 (ternary) vs 0.024 (control). Per seed in `results/round4_metrics_appendix.json`.
- **Other deltas (ternary − control), all CIs straddling 0:**
  - AUROC +0.007 [−0.003, +0.017]
  - F1 +0.016 [−0.003, +0.037]
  - Brier −0.003 [−0.009, +0.002]
- **Per task, test F1** (ternary / control):
  - QA 0.627 / 0.594
  - Summary 0.445 / 0.378
  - Data2txt 0.822 / 0.821
- **GROUNDBENCH heldout (secondary) accuracy:** 0.377 / 0.435 (per seed in `results/round4_metrics_appendix.json`).
- **Pattern across rounds 2–4:** no estimate has suggested ternarisation *degrades* this student's calibration. It remains unanswered under the pre-registered rules.

## Execution
**Stopping:** all **16 of 16** runs ended on `plateau_plus_1h` (patience 1, then +1 h), with no caps, no host failures, no resumes and no continuations.

| arm | plateau epochs (seeds 0–7) | best epochs (seeds 0–7) | evaluations per seed |
|---|---|---|---|
| ternary | 4 4 4 5 4 3 5 4 | 7 3 7 4 3 5 9 5 | 6–9 |
| control | 4 3 2 5 5 5 5 4 | 3 6 6 8 4 4 4 7 | 6–10 |

The best epoch came *after* the plateau epoch in 5 of 8 ternary seeds (seeds 0, 2, 5, 6, 7) and 4 of 8 control seeds. Patience 1 is noisy, and the +1 h window recovered those epochs; the rule was identical for both arms. Patience 2 was considered and not adopted (brief §3).

**Teardown:** per instance, gated on a verified pull (operator instruction 18:43 CEST, installed 16:45Z without touching training).

| instance | seeds | created → destroyed (UTC) | hours | cost |
|---|---|---|---|---|
| 55033511 | 0, 1 | 13:59:36 → 19:50:11 | 5.84 | $2.60 |
| 55034278 | 2, 3 | 14:04:41 → 20:37:00 | 6.54 | $2.82 |
| 55034605 | 4, 5 | 14:06:53 → 20:23:58 | 6.28 | $2.86 |
| 55035690 | 6, 7 | 14:13:43 → 20:35:31 | 6.36 | $2.81 |
| smoke 55030017 | 2, 3 (tiny) | 13:37:56 → 13:49:12 | 0.19 | $0.07 |
| **total** | | | | **$11.15** (brief estimate about $13) |

- **Every final pull verified before deletion:** 44 files matched by size and sha256, and 20 prediction files passed the content checks. All passed on the first attempt.
- **Each instance was destroyed 7 s after its pull verified** (11–81 s after its job reported DONE), independently of the others. Zero instances remain.

**Deviations from the brief (all procedural, none touching training or analysis code):**
1. There was no separate BitNet CPU smoke. BitNet passed end to end on the vast GPU smoke, and the resume code is arm-independent.
2. Monitor pull bookkeeping changed: rsync code 24 counts as success, and `*.tmp` is excluded.
3. The driver falls back to the next-cheapest offer when an offer vanishes (`no_such_ask`, which happened twice; no instance was created either time).
4. Per-instance teardown is now gated on `vast/verify_r4_pull.py` (operator instruction).

The training code (`r4_run.py`, `r3_student.py`, `r4_job.sh`) and `eval_round4.py` are byte-identical to their pre-registered hashes.

## What this leaves (needs a go; nothing is running)
- **Q2 is now blocked by the reference model, not by noise.** The ternary student is at the gate; the fp control is reliably below it.
- **The cleanest next step is a matched control:** the **same BitNet b1.58 2B4T architecture in full precision.** Microsoft publishes bf16 master weights alongside the packed ternary model; I have not yet verified their availability or licence.
  - With the same pretraining, size and depth, any calibration difference is attributable to ternarisation itself. That is the question Q2 actually asks.
  - The recipe, gate set, seeds and analysis would be reused unchanged. Cost would be about 4 × 3.5 h ≈ $6 (only the new control arm needs training; the 8 ternary seeds can be reused, but only if pre-registered as such).
- **Lowering the gate threshold is not recommended.** It would be an outcome-driven change after seeing these results.

## Not claimed
- That ternarisation preserves or improves calibration: Q2 is unanswered.
- That ternarisation improves capability: the control is a different model.
- Any "first small grounding judge" claim.

## Errata (2026-10-13, from REVIEW_EXTERNAL §D; no verdict or number changes)
- **D1:** the best epoch came after the plateau in **5 of 8** ternary seeds, not 4. The earlier text said "4 of 8 seeds per arm". The table above was always correct; only the summary sentence miscounted.
- **D2:** gate CI half-widths are ±0.0155 (ternary) and ±0.0162 (control). The earlier text said "±0.015".
- **D3:** the GROUNDBENCH heldout accuracies and the exploratory Platt ECEs were not in `results/round4_metrics.json`. They are now recomputed per seed from the raw pulled predictions by `round4_appendix.py` into `results/round4_metrics_appendix.json` (0.3773 / 0.4349; 0.0148 / 0.0243). `round4_metrics.json` itself is unchanged.
- The pre-errata text is kept as `ROUND4_RESULT.md.pre-errata` (hash `468183f6…` in PREREG.sha256).
