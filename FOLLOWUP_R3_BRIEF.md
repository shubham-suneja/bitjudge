# bitjudge round 3: LoRA on the top of the truncated body + 8.7K more teacher labels (PRE-REGISTERED PLAN)

**Status: planning only. Nothing launched, no GPU used. Awaiting Shubham's go.**
**Written:** 2026-10-08, after ROUND2_RESULT and before any round-3 computation; hashed in `groundbench/PREREG.sha256`.
**Budget:** everything fits one 45 GPU-h Kaggle week. Hard caps total **29.5 h**; the estimate is about **18–20 h**.

## 0. Why
In round 2 both frozen-body students failed the gate (ternary 0.755, fp 0.787; threshold 0.85). Their calibration was fine (ECE 0.025); their discrimination was the problem, and long summaries were the weak spot (within-task AUROC about 0.6). Round 3 attacks both causes named in ROUND2_RESULT §3:
- **(a)** let the body adapt: LoRA;
- **(b)** more and more varied training signal: teacher labels for every remaining eligible RAGTruth-train response, including **2,687 more summaries**.

The question, gate, estimand, margin and decision table are **unchanged** from FOLLOWUP_BRIEF §4–5.

## 1. Option (b): teacher labels for the remaining RAGTruth-train responses (runs first)
- **Pool: 8,740 responses.** These are RAGTruth train, quality "good", not already labelled, and from **no** platt/val/test source. By task: Data2txt 3,221, QA 2,832, Summary 2,687; 45.6% hallucinated. Counted from `ragtruth/raw` on 2026-10-08.
- **Teacher.** Identical to rounds 1–2: Clef-27B nf4/fp16 on 2×T4, Decision Index schema (`ragtruth/di_adapter.py`). Targets go through the **frozen** Platt fit (`teacher/platt_27b_ragtruth.json`). Nothing is refit.
- **Runs.** Two concurrent sessions (R3-b1, R3-b2) of about 4,370 responses each, on the `make_notebook.py` task-loop path that already ran successfully twice.
- **Cost.** At the measured **4.17 s/call** (round 1, n = 4,998), each session is about 5.1 h plus 0.15 h load. **Cap 6.5 h per session.** Partial outputs are written incrementally and used as they stand if a cap binds; the number used is reported.

## 2. Option (a): LoRA on the top of the truncated body, both arms
**Design.** Each body is truncated just above its round-2-selected depth d*:

| | d* (round 2, by val KL) | cached | trainable |
|---|---|---|---|
| ternary (BitNet 2B4T) | 15 | residual stream entering layer 16 | **LoRA on layers 16–17**, then the head reads the output of layer 17 |
| control (Qwen2.5-1.5B-Instruct) | 21 | residual stream entering layer 22 | **LoRA on layers 22–23**, then the head reads the output of layer 23 |

d* was chosen on distill data only (round-2 Stage L, val KL), so no test information enters. Because layers 1…d* are frozen, their output is **cached once**; each training step then runs only two decoder layers plus the head. Running the full body every step would cost about 25 GPU-h for the ternary arm.

**LoRA spec (identical for both arms).**
- Rank 16, α 32, dropout 0.05.
- Adapters on q/k/v/o and gate/up/down of the two layers, implemented as our own fp32 wrapper `y = W·x + (α/r)·B·A·x`; the base weights stay **frozen**.
- On BitNet, `W` stays the packed ternary `AutoBitLinear`, run in fp32 activations as in round 2.
- **Honest framing:** the ternary arm becomes "ternary body + about 1.4M full-precision adapter parameters on 2 layers" (≈ 0.06% of the body). It is reported that way, never as purely ternary.

**Head.** Unchanged: Clef `JointSchemaHead`, width 1024, `hidden_size` = the body's.

**Cache format (round-2 lessons carried over).**
- Each token is stored as an fp32 RMS scale plus the fp8 e4m3 normalised vector, so the *raw* residual can be reconstructed for the next decoder layer. The layers are not scale-invariant; only the head's input was.
- Body dtype: BitNet **fp32** (fp16 is non-finite, measured). Qwen keeps the fp16 agreement rule (passed in round 2: min cosine 0.99999).
- **Disk guard: 60 GB.** Round-1 v4 survived about 69 GB; launch 1 was killed at about 95 GB.
- **Fixed train cap K = 16,000.** Both arms use the first 16,000 items of one seeded permutation of the merged train pool (4,998 + 8,740 DI responses + 5,000 claims = 18,738). This is fixed in advance so the arms are identical without cross-session coordination. Projected BitNet disk is about 55 GB (16K × ~2.8 MB + eval about 8.5 GB); Qwen about half that.

**Training (identical for both arms).**
- KL to the recalibrated teacher targets (verdict → frozen 4-class recalibration; DI → frozen Platt).
- **T = 1 only.** T = 1 won every prior selection (round 1, and both round-2 arms), and fixing it saves a sweep.
- AdamW, lr 2e-4 for head and adapters, cosine schedule with 6% warm-up, batch 8, **max 4 epochs**, early stopping on val KL (patience 1), best-epoch weights kept.
- **Two seeds, run in parallel on the two T4s: seed 0 and seed 1.** **The gate and Q2 use seed 0** (fixed now). Seed 1 is reported as run-to-run variation. If seed 0 passes and seed 1 fails, the result is flagged **"fragile pass"**.

## 3. Gate and decision table: unchanged (FOLLOWUP_BRIEF §4–5)
- **Gate:** RAGTruth-val AUROC ≥ 0.85 (300 responses, gold), computed for each arm's seed-0 student **before** any test prediction.
- **If both pass, Q2 is answered:** ΔECE = ECE(ternary) − ECE(fp) on RAGTruth test, paired cluster bootstrap over 450 sources, margin 0.02.
  - CI upper ≤ +0.02 → survives;
  - CI lower > 0 → degrades;
  - otherwise inconclusive.
- **Otherwise:** a capability result, an anomaly, or a negative, exactly per the table.
- **Secondary:** GROUNDBENCH heldout and per-task RAGTruth. **Exploratory:** student Platt on the platt slice.

## 4. Implementation gates (CPU, before any GPU; failing any one blocks launch)
1. **Layer-replay fidelity.** Running the two LoRA layers (adapters at zero init) from the fp8 + scale cache must reproduce full-forward `hidden_states[d*+2]` with per-token cosine **≥ 0.99**, both arms, 20 items.
2. **Frozen base.** After 20 steps, base weights are unchanged (fingerprint) and gradients reach only the adapters and the head.
3. **Stage smoke, both arms:** cache → train (2 seeds) → gate → predict on tiny slices. Then the orchestration smoke of the generated notebooks, including the budget-rule branches.
4. **Teacher-label rows** build with the DI adapter, the corpus disjointness asserts pass, and the new dataset files are byte-verified after upload.

## 5. Budget for one 45 h week (measured rates where they exist; estimates flagged)

| session | content | estimate | **hard cap** |
|---|---|---|---|
| R3-b1 | 27B teacher, 4,370 DI responses (4.17 s, measured) + load | 5.2 h | **6.5 h** |
| R3-b2 | same, other half | 5.2 h | **6.5 h** |
| R3-T (ternary) | cache layers 1–15: ~19.9K items at ~0.8 s/item/GPU (**estimate**: half the measured 1.6 s full fp32 forward) ≈ 2.2 h; LoRA training: 2 fp32 layers + head, ~1.4 s/step (**estimate**, ±50%) × 2,000 steps/epoch × ≤ 4 epochs, seeds on separate GPUs ≈ ≤ 3.1 h; gate + predict 0.25 h | ≈ 5.7 h | **7.5 h** |
| R3-F (control) | cache layers 1–21 fp16, ~0.3 s/item (**estimate**) ≈ 0.85 h; LoRA training fp16 layers, ~0.25 s/step (**estimate**) ≈ 0.6 h; gate + predict 0.15 h | ≈ 1.8 h | **3.0 h** |
| contingency | rerun of R3-F with R3-T's actual train subsample, if a ternary budget rule binds | (1.8 h) | **(3.0 h)** |
| **total** | | **≈ 17.9 h** (+1.8) | **26.5 h (+3.0) = 29.5 h ≤ 45 h** |

**Budget rules inside R3-T and R3-F** (fixed now, applied mechanically by the notebook):
1. After the first 100 training steps, measure the step time and project the training time.
2. If max_epochs does not fit in the remaining time minus the gate/predict reserve, reduce max epochs, but not below 2.
3. If 2 epochs still do not fit, train on the largest seeded-order prefix of the cached train set that fits 2 epochs. Report the number, and the contingency control rerun applies so both arms see the same items.

Disk is bounded by the 60 GB guard plus the K = 16,000 cap.

**Sequencing.**
1. R3-b1 ‖ R3-b2 (2 concurrent sessions, about 5.2 h wall).
2. Locally: merge labels, build the round-3 dataset, verify.
3. R3-T ‖ R3-F (about 5.7 h wall).
4. Contingency, if triggered.

Wall time end to end is about 12–13 h plus local prep.

## 6. Risks (stated now)
- **The two step-time estimates are the biggest uncertainty.** The 100-step measurement and the epoch rule bound the damage. The worst case is 2 epochs on a train prefix, still inside the caps.
- **fp8 noise in the residual.** It enters a decoder layer, not just a LayerNorm-ed head. Implementation gate 1 measures it (cosine ≥ 0.99), and it is identical across arms.
- **Disk-quota margin.** At 60 GB we are below the 69 GB observed safe level, but the true limit is unknown. The guard stops train caching rather than failing.
- **Adapters move the ternary arm off pure ternary** (about 1.4M fp parameters). Any Q2 claim must say "ternary body with small fp adapters".
- **Both arms fail again.** That would be a strong negative: LoRA plus more data at about 2B frozen-bottom still can't distil Clef-27B's grounding judgement to AUROC 0.85. It is reportable, and the only remaining lever would be full fine-tuning, which would need a new brief.

## 7. Claims discipline
Unchanged (amendment §4): no "first small grounding judge". If Q2 is answered, the claim is: *"ternary (BitNet b1.58, with 2-layer fp LoRA) vs capability-matched fp (Qwen2.5-1.5B, same LoRA) distilled judges differ in RAGTruth ECE by x [CI]"*, at this scale and recipe only.

## Addendum R3-A (2026-10-08, before any round-3 launch): hybrid platform (operator/Shubham GO)
- **(b) teacher labels on Kaggle.** Same validated 27B nf4 pipeline: `make_notebook.py` runs `label_r3a` / `label_r3b`, with 4,370 responses each. The 8,740 eligible responses are shuffled with seed 20261003 before splitting, so each half, and any prefix a cap truncates, is task-balanced.
  - **Caps are 5.6 h per session**, not 6.5 h, so both fit the 11.7 h left in this Kaggle week. The estimate is about 5.2 h each.
  - If a cap binds, the labelled prefix is used and the count is reported.
- **(a) LoRA training moves to vast.ai** (RTX 4090), driven by SSH/rsync scripts instead of Kaggle notebooks. **Gates, decision table, estimand, margin, data, targets and the training recipe in §2–3 are unchanged.** Instance rules (Shubham):
  - Create an instance only when the job is ready, and destroy it immediately after pulling results. A local watchdog destroys it on finish, failure or wall-cap. Never idle overnight.
  - On-demand only, never interruptible, with host reliability > 0.99.
  - Verify the GPU with `nvidia-smi` before the run.
  - Checkpoint training every ~5 min on the instance, with the latest checkpoint rsynced home regularly, so a host failure costs minutes.
  - Run a cheap short-lived smoke instance first (about $0.20), destroy it, then the real run.
- **Disk.** vast disk is provisioned explicitly (no hidden quota), but the fp8 + scale cache format, the 60 GB guard and K = 16,000 are kept as pre-registered.

## Addendum R3-B (2026-10-09, operator relay from Shubham; written BEFORE the corrected rerun): stopping rule
**Post-hoc and disclosed.** The amendment was made after round-3 run 1, and applies identically to both arms and both seeds.
- **Stopping rule (Shubham, verbatim: "Do a run until the loss stops falling plus 1h"):**
  - No fixed epoch cap.
  - The **plateau** is the first epoch whose val KL fails to improve on the best so far (patience 1, as before).
  - Training then continues for **1 hour of wall time**, after which val KL is evaluated on the partial epoch and training stops.
  - The **student is the best checkpoint by val KL** across all evaluations, including post-plateau ones.
  - Each seed applies the rule independently.
- **LR schedule.** This is a forced consequence: cosine needs a fixed horizon, which an open-ended run lacks. It is now linear warm-up over the first 6% of epoch-1 steps, then a constant lr of 2e-4.
- **Hard caps.**
  - Per-arm deadlines: control (Qwen, run first) **3.0 h**, ternary (BitNet) **4.5 h**.
  - Whole instance: **8 h** (vast watchdog), about $3.3 at $0.41/h.
  - If a deadline binds before plateau + 1 h, training stops gracefully. Val is evaluated, checkpoints are kept, and `stop_reason = cap_bound` is recorded and reported.
- **The step-100 budget rule is disabled.** The deadline replaces it.
- **Fixes from ROUND3_RESULT §4 are kept:**
  - no concurrency double-count;
  - right-sized wall budgets;
  - properly detached remote job, with a RUNNING check; the first 5-minute pull is verified to land.
- **Unchanged:** K = 16,000 (the same seeded items for both arms), T = 1, seeds 0 and 1, the reused teacher labels, the gate (RAGTruth-val AUROC ≥ 0.85, seed 0), the decision table, the ΔECE margin of 0.02, and the evaluation.
- **Tested on CPU before launch:** the plateau → +window → stop path and the cap_bound path, both seeds.

## Addendum R3-C (2026-10-09 06:18 CEST = 04:18Z, operator relay from Shubham; applied DURING the corrected rerun, inst 54961481): wall caps removed
**Post-hoc and disclosed.** Shubham, verbatim: "Don't cap the instances, wait for them to hit plateau."
- **Stopping rule:** the **only** stopping rule is now val-KL plateau (patience 1) + 1 h of wall time, per seed, for both arms equally. The 3.0 h (control) / 4.5 h (ternary) per-arm deadlines and the 8 h instance cap from R3-B are dropped.
- **Cost safety is monitoring only.** The watchdog logs elapsed time and cost every 5 min. It never kills a RUNNING job; it destroys the instance only after the final pull on STATUS DONE/FAILED.
- **How it was applied to the live run:**
  - `r3_run.py` skips the deadline check when `<job root>/NO_CAP` exists. Patched on the instance and the flag created at ~04:20Z.
  - The old capped driver was SIGKILLed so its EXIT trap would not destroy the instance, and was replaced by `vast/vast_monitor.sh`. That script pulls everything except checkpoints every 5 min, and the checkpoints (1.3 GB each) every ~30 min in the background.
- **Known limitation, disclosed:** the control-arm train processes were already running and hold their 3.0 h deadline in memory (06:56:20Z, so the effective stop is ~06:46Z). Those processes did **not** pick up the change. If they record `stop_reason = cap_bound`, the control is continued from its checkpoint under the no-cap code, if the operator chooses that remedy, and the continuation is reported as such. The ternary arm (not yet started at 04:20Z) runs fully uncapped.
- **Operator decision (relayed ~05:20Z): option (a).** Do not kill the healthy run. If the 3 h cap binds on a control seed before plateau + 1 h, that seed is continued from its checkpoint, uncapped. The interruption and continuation are reported openly. Total effective training for both arms remains governed by the plateau + 1 h rule, so equal treatment holds at that level.
- **Continuation procedure (fixed before any cap could bind; CPU-tested; `student/r3_continue.py`, `vast/r3_continue.sh`):**
  - **Scope and trigger.** It applies only to seeds whose `stop_reason = cap_bound`; any other stop is left untouched. It is triggered automatically by the watchdog when the job reports DONE, and the instance is destroyed only after it completes.
  - **Mechanically continuous resume.** Training resumes the *same* epoch at the same step, with the same permutation, optimiser state and constant LR.
  - **The interruption gap does not count.** The gap between the cap and the resume is excluded from the +1 h window, so the window counts training wall time only.
  - **The cap-time partial evaluation:**
    - It stays in history (flagged `cap_eval`) and remains a best-checkpoint candidate.
    - It plays **no part in plateau detection**: the plateau compares against the best epoch-boundary evaluation only, exactly as an uninterrupted run would.
  - **The capped state is preserved.** Its gate, predictions, train json and checkpoints are kept under `out/qwen_capbound/` and reported alongside.
  - **Timing:** the continuation runs **after** the job's ternary arm, not concurrently. Two Qwen seeds already use 22.7 / 24 GB on the 4090, so sharing the GPU with BitNet is impossible. Running it sequentially also keeps the same 2-process GPU-sharing pattern as every other training minute in both arms.
