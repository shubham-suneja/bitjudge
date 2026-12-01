# Probe B result: Clef-27B (nf4, 2×T4) as teacher

**Date:** 2026-10-03 · **Pre-registration:** [`PROBE_B_PREREG.md`](PROBE_B_PREREG.md) · **Kernel:** `shubhamsuneja/bitjudge-clef27` v2 (25.2 GPU-min) · **Outputs:** `kaggle/out_v2/`, `results/probe_b_metrics.json`

## Verdict: FAIL → fall back to Option A, per the operator rule

| gate (pre-registered, distill_dev, n = 193) | threshold | Clef-27B | result |
|---|---|---|---|
| weakened recall | ≥ 0.50 | **0.277** | fail |
| raw ECE | ≤ 0.10 | **0.132** [95% CI 0.104–0.191] | fail |

**The failure belongs to the model, not to the quantisation.** In the same nf4 / fp16 / T4 pipeline, Clef-flash agrees with our CPU fp32 run:

| check (40 cases) | value | flag threshold | flagged? |
|---|---|---|---|
| argmax agreement | 97.5% | < 90% | no |
| mean \|Δp\| | 0.019 | > 0.05 | no |

On those 40 cases, ECE was 0.336 for nf4 and 0.263 for fp32, so 4-bit may add a little miscalibration. That is small next to a gate miss of +0.032 ECE, and nowhere near the weakened-recall miss of 0.22.

## What the 27B does

| distill_dev (same 193 cases) | Clef-27B | Clef-flash (Phase 2) |
|---|---|---|
| accuracy | **0.710** [0.655–0.763] | 0.585 |
| macro-F1 | **0.734** | 0.612 |
| ECE | 0.132 | 0.170 |
| Brier | **0.430** | 0.591 |
| weakened recall | 0.277 | 0.154 |
| unsupported / contradicted recall | 0.89 / 0.89 | 0.59 / 0.74 (all cases) |
| AUROC p(weakened), weakened vs grounded | **0.908** | 0.815 (all cases) |

- **Better than flash almost everywhere.** It no longer accepts fabricated details (absent_detail 0.86 vs 0.47). It catches wrong numbers (0.89 vs 0.52) and entity swaps (0.82). It precision-hits weakened (0.86).
- **It keeps flash's core blind spot.** Dropped caveats (1 of 15) and over-generalised scope (1 of 15) are still called grounded at confidence 0.69–0.82. The one distortion type that improved is quantifier and certainty upgrades (12 of 18).
- **Larger scale changes how much the model *ranks* overstatement, not how often it *says* it.** AUROC 0.91 against recall 0.28: the signal is in the logits, as it was for flash, only stronger.

## Post-hoc (not pre-registered), decision-relevant
I cross-fitted the same 4-parameter recalibration (temperature plus class offsets) **within distill_dev**: 2 source-grouped folds, averaged over 5 random fold assignments. heldout_test is untouched for the 27B. `posthoc_probe_b.py` → `results/probe_b_posthoc_crossfit.json`.

| distill_dev, cross-fitted | accuracy | macro-F1 | ECE | Brier | weakened recall |
|---|---|---|---|---|---|
| **Clef-27B + recal** | **0.866** | **0.878** | 0.069 | **0.200** | **0.81** |
| Clef-flash + recal (Option A) | 0.789 | 0.809 | 0.065 | 0.301 | 0.73 |

On this evidence a recalibrated 27B beats the Option A teacher by about 8 points of accuracy and 8 points of weakened recall. Caveats:
- It is post-hoc.
- n = 193, with fewer than 100 cases per fit.
- The real-seed and class-prior problems found for flash+recal (CLEF_BASELINE.md §5) have not been tested for the 27B. Its real-seed cases are all in heldout_test or were never run.

## Fallback to Option A: the teacher's limits, stated plainly
Per the operator rule, the **teacher is now Clef-flash + dev-fit recalibration** (`posthoc_bias.py`: T = 0.31; offsets +6.3 / +8.5 / +7.7 for weakened / unsupported / contradicted, relative to grounded). What a student distilled from it inherits:
1. **Ceiling.** About 0.785 accuracy and ECE 0.085 on heldout_test (CI 0.74–0.83), on GROUNDBENCH's own class mix. That is the best the student can be expected to match.
2. **Worse on real citations.** 0.78 → 0.69 on the 45 real bitdram claims. It flags 5 of 28 genuinely grounded claims as weakened and **still calls "SK Hynix MAJ3 97.91%" grounded**.
3. **Prior-dependent.** The offsets encode a 33%-weakened benchmark. At a realistic 80%-grounded audit mix, about **half its flags are false** (flag precision 0.52, recall 0.87). It is a triage filter, not an arbiter.
4. **Blind on dropped caveats and scope.** These are the distortions where the base model's signal is weakest (raw drop_caveat p(true) 0.14). The recalibrated teacher is least reliable exactly where citation distortion most often happens.
5. **Calibration is borrowed.** Its good ECE comes from 4 parameters fit on 193 synthetic cases, not from the model. "Does calibration survive ternarisation?" will therefore compare the student against a *recalibrated* teacher. The student's head should be distilled on the recalibrated soft targets, and LANEA_RESULT must say so.

## Cost facts for Phase 3 (measured)
| | |
|---|---|
| Clef-27B on 2×T4 (nf4) | 2.9 s/case at ~900 tokens. 10K teacher pairs ≈ **8 GPU-h** plus 8 min download and load |
| Clef-flash on 2×T4 | not timed separately; expected about 3× faster than the 27B. CPU is 34 s/case, ~4 days for 10K, so not viable |
| GPU used this week | about 0.5 h (probe v1 failed in seconds; v2 took 25 min) |

## Decision requested
The operator rule says Option A. The post-hoc table says the recalibrated 27B is the stronger teacher, at about 8 GPU-h of labelling. **I have not started Phase 3 distillation.** Please confirm one of:
- **A (as ruled):** Clef-flash + recal labels the 10K pool.
- **A′:** Clef-27B + the same recipe of offsets fit on distill_dev, then labels the pool. The recal fit is first validated once on heldout_test (the 27B has never seen it) together with the real-seed and prior checks.
