# bitjudge round 4: a gate and a Q2 test that can actually separate the arms (PRE-REGISTERED)

**Status:** written and hashed in `groundbench/PREREG.sha256` BEFORE any round-4 training or result exists. Authorised by Shubham (operator relay, 2026-10-09 15:13 CEST): *"Go ahead with round 4 same rules plateau +1h."*
**Predecessor:** ROUND3_RESULT.md §0 (corrected run 2). Verdict: ANOMALY (ternary gate 0.853 PASS, control 0.843 FAIL). Q2 was not answered.

## 1. Diagnosis: why round 3 could not answer Q2
1. **The gate set was too small.** It had 300 RAGTruth-val responses (130 hallucinated). The 95% CI of a gate AUROC was about ±0.045, so 0.843 and 0.853 are statistically indistinguishable (paired difference +0.010 [−0.019, +0.038]).
2. **Seed variance is as large as item noise, and larger for calibration.** Measured on the round-3 run-2 test predictions (2,700 items, 2 seeds per arm):
   - Test AUROC, seeds 0 / 1: ternary 0.857 / 0.861, control 0.869 / 0.847.
   - **Test ECE, seeds 0 / 1:** ternary 0.010 / 0.032, control 0.042 / 0.019.
   - **So ΔECE (ternary − control) was −0.031 on seed 0 but +0.013 on seed 1.** A single-seed Q2 estimate is unreliable however large the test set.
   - Seed SD estimates (from only two seeds, so rough): AUROC about 0.002–0.015; ECE about 0.015–0.016 per arm.
   - Item-level cluster-bootstrap SE at n = 2,700: AUROC about 0.008 per arm, 0.005 for the paired difference; ΔECE about 0.009.
3. **The gate rule was a knife-edge point threshold** applied to one seed, with no account of uncertainty.

## 2. Design changes (everything not listed in §2–§4 is IDENTICAL to round 3 run 2)
**2.1 Larger gate set (gold labels, held out by source document).**
- **Construction** (`student/build_r4_data.py`, seed 20261009): **500 source documents** drawn from the round-3 training pool's 2,312 RAGTruth train-split sources, stratified by task type with proportional allocation (Data2txt 176, QA 167, Summary 157).
- **Size: G = every train-split response of those sources = 2,974 responses, 1,375 hallucinated (46%)**: Summary 942, QA 976, Data2txt 1,056.
- **Disjointness:** G is disjoint by source from training, from st_val (used for stopping), from the platt slice and from RAGTruth test. This is asserted in the build script.
- **Gold labels:** RAGTruth (hallucinated iff any span label), cross-checked against the corpus `gold_hallucinated` (0 mismatches).
- **Separation from early stopping.** Val KL for early stopping is still computed on the unchanged `st_val` (RAGTruth val 300 + GROUNDBENCH distill_dev, teacher targets). The gate no longer reuses the stopping set: in round 3 the gate was those same 300 val items.

**2.2 Training pool and K.**
- **What leaves the pool:** all items from the 500 gate sources (3,662: response-level and sentence-level), taking the pool from 18,252 to **14,590**.
- **K changes from 16,000 to 14,000** (the first 14,000 of the same seeded permutation; identical for both arms). This is a forced consequence of carving out G.
- **Teacher labels are reused unchanged** (frozen 27B + Platt targets), so there is no new Kaggle labelling.

**2.3 Eight seeds per arm (0–7) instead of two.**
- **Seeds 0 and 1 are retrained from scratch**: the K and the pool differ from round 3.
- **Run as 4 seed pairs, one vast.ai 4090 instance per pair:** (0,1), (2,3), (4,5), (6,7).
- **Each instance runs BOTH arms on its pair**, as in round 3: control first, then ternary, with the two seeds training concurrently on the one GPU.
- **Why this layout:**
  - Every host contributes exactly one seed pair to each arm. Host speed therefore cannot favour an arm, which matters because the +1 h window is wall-clock.
  - Each arm sees the same 2-process GPU-sharing pattern as in round 3.

## 3. Stopping rule: EXACTLY round 3 run 2 (amendments R3-B and R3-C), per seed, both arms identical
- **Plateau:** the first epoch whose val KL fails to improve on the best so far (**patience 1**). Training then continues **1 h of wall time**, val KL is evaluated on the partial epoch, and training stops.
- **No epoch cap.** LR: linear warm-up over 6% of the epoch-1 steps, then constant 2e-4.
- **The student is the best checkpoint by val KL** across all evaluations, including post-plateau ones.
- **NO wall caps anywhere** (standing rule R3-C):
  - `student/r4_run.py` has no deadline check and no step-100 budget rule, and the monitor never kills a running job.
  - Cost is monitoring only: elapsed time and estimated $ are logged every 5 min.
- **Host failure: resume from the last pulled checkpoint**, on the same or a new instance. The outage (since the checkpoint was written) is excluded from the +1 h window, because checkpoints carry `saved_ts`. Any such event is reported.
- **Patience 2 was considered and NOT adopted.**
  - *Why it was considered:* in round 3, two of four seeds reached their best epoch *after* declaring the plateau (control s0 best at 6 after plateau 5; ternary s1 best at 6 after plateau 4), so patience 1 can stop early.
  - *Why not:* Shubham directed "same rules". The +1 h window already absorbs most of this (it is how those two seeds found their best epochs). And changing the rule would break comparability with round 3.

## 4. Analysis (`eval_round4.py`, applied mechanically; tested on synthetic data before launch)
**Order:** `eval_round4.py gate` computes the gate from the gate-set predictions only, writes `results/round4_gate.json` and appends its hash to PREREG.sha256 **before** any test metric is computed. `eval_round4.py full` refuses to run without it.

**Statistics:**
- Every CI is a two-level percentile bootstrap (B = 2000). Source documents are resampled with replacement, shared across arms so comparisons are paired. Within each arm, the 8 seeds are resampled with replacement.
- Per-arm ECE CIs from a percentile bootstrap sit above the point estimate, because binned ECE is biased upward under resampling. This is the same estimator as rounds 2–3. Decisions rest on the paired difference, which is much less affected.

**Gate (per arm).** G = mean over the 8 seeds of AUROC on the 2,974-response gate set. Threshold 0.85, unchanged from rounds 2–3:
- **PASS** if G ≥ 0.85 (the same point rule as before);
- **FAIL** if the CI95 upper bound < 0.85;
- otherwise **BORDERLINE**.

**Capability parity.** ΔG = G(ternary) − G(control). Parity holds if its CI95 lies inside [−0.02, +0.02].

**Q2 (unchanged estimand, now averaged over seeds).**
- ΔECE = mean over seeds ECE(ternary) − mean over seeds ECE(control), on RAGTruth test (2,700). ECE is binary with 15 bins, exactly as in rounds 2–3. Margin 0.02.
- **SURVIVES** if the CI95 upper bound ≤ +0.02; **DEGRADES** if the CI95 lower bound > 0; otherwise **INCONCLUSIVE**.

**Decision table:**

| gate outcomes | Q2 |
|---|---|
| both PASS | interpreted |
| neither FAIL, at least one BORDERLINE, parity holds | interpreted, labelled "capability-matched near the gate" |
| neither FAIL, at least one BORDERLINE, no parity | not answered |
| exactly one FAIL | CAPABILITY result for that arm; not answered |
| both FAIL | NEGATIVE; not answered |

**Disclosure on the BORDERLINE/parity row.** It is new, and it was designed after seeing round 3's 0.853 / 0.843.
- *Rationale:* the gate exists so that Q2 compares two students that are (i) competent and (ii) capability-matched. With a precise gate, "within noise of 0.85 and matched to the other arm" meets both aims better than an arbitrary point cut-off.
- *What is unchanged:* PASS keeps the old point rule, so the round-3 rule is a special case.
- *What is separate:* an outcome reached via this row is labelled as such in the report.

**Expected precision** (from the §1 noise estimates, so rough):
- **Per-arm G:** about ±0.019. Items about 0.008 and seeds about 0.005 (SE).
- **ΔG:** about ±0.014.
- **ΔECE:** about ±0.024. Item component about 0.009 SE, fixed by the 2,700-item test set; seed component about 0.008 SE with 8 seeds.
- **What this means for Q2:**
  - It resolves SURVIVES if the true ΔECE ≲ −0.004, and DEGRADES if ≳ +0.024.
  - Doubling to 16 seeds would only reach about ±0.021 at double the cost, so 8 seeds is the knee.
  - Values between those resolve as INCONCLUSIVE, an honest outcome with a quantified interval.

**Descriptive (no decisions):** per-seed metrics, F1/AUROC/Brier deltas, per-task F1, exploratory per-student Platt (on the platt slice), GROUNDBENCH heldout, and stop reasons and plateau epochs for all 16 runs.

## 5. Platform and discipline (as round 3; standing rules)
- **vast.ai:** on-demand RTX 4090, reliability > 0.99, pytorch 2.6 image, `TORCHDYNAMO_DISABLE=1`. `nvidia-smi` must show the 4090 before anything runs. Instances avoid machines already in use by this round.
- **Smoke tests first:**
  - A CPU smoke of `r4_run.py` on both arms, including a kill-after-plateau + resume with outage exclusion.
  - Then one cheap vast smoke instance (both arms, tiny slices, seeds 2 and 3, about $0.20), destroyed after it reports DONE.
  - The real launch follows only if both pass.
- **Data handling:**
  - Checkpoints every 5 min on the instance.
  - Outputs and logs pulled home every 5 min.
  - Checkpoints (1.3 GB) pulled every ~30 min in the background, so host-failure loss is ≤ about 35 min.
- **Destroy discipline:**
  - Any failure before the job is confirmed RUNNING destroys the instance (driver EXIT trap).
  - After that, `vast/vast_monitor_r4.sh` destroys **only after the final pull on DONE or FAILED**, and verifies the instance is no longer listed.
  - Nothing kills a running job.
- **Code:** `student/r4_run.py` (derived from `r3_run.py`: gate eval set, any seed id, no caps, outage exclusion), `student/r3_student.py` (unchanged), `vast/r4_job.sh`, `vast/vast_r4.sh`, `vast/vast_monitor_r4.sh`, `eval_round4.py`, `student/build_r4_data.py`. Hashed below with the data.

## 6. Budget (no caps, so this is an estimate, not a limit)
- **Per instance, from round-3 rates scaled to K = 14,000:**
  - control: cache about 0.2 h + train about 2.5–3 h;
  - ternary: cache about 0.6 h + train about 3–3.5 h;
  - predict about 0.3 h.
- **Total per instance:** about 7–7.5 h at about $0.43/h, roughly $3.2.
- **Four instances in parallel:** **about $13 total (plausible range $10–18), wall time about 7.5 h**, plus about $0.20 for the smoke. No Kaggle GPU.

## 7. Not claimed in advance
No claim of "first small grounding judge", and no claim beyond what the decision table yields. Every seed is reported, including any host failure or resume.
