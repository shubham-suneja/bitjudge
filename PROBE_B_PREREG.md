# Probe B: Clef-27B (4-bit) as teacher. Pre-registration

Written 2026-10-03, before any Clef-27B output exists. Operator decision: "GO with Option B as a bounded probe".

## What runs
- **Model and loading:**
  - `Cloudflare/clef`: 27.4B parameters (Qwen3.8-27B base, `Qwen3_5ForConditionalGeneration`) plus its joint head. The loader code is byte-identical to clef-flash's.
  - Loaded with bitsandbytes **nf4, double quantisation, fp16 compute**, split across 2× T4.
  - The joint head stays unquantised (fp32).
- **Judge schema:** identical to Phase 2. `QUESTIONS` is imported from `run_clef.py`, and the notebook asserts that the file's SHA-256 matches `PREREG.sha256`.
- **Cases:** GROUNDBENCH **distill_dev only** (193 cases, 37 source documents). **heldout_test is not touched by this probe**, which keeps it clean for Phase 3.

## Gate (operator-specified, point estimates on distill_dev)
**PASS ⇔ weakened recall ≥ 0.50 AND raw ECE ≤ 0.10** (top-label, 15 equal-width bins, no recalibration).
- PASS → Clef-27B becomes the Phase 3 teacher.
- FAIL, or the model will not run → fall back to Option A (Clef-flash + dev-fit recalibration), with its limits stated plainly.

Reported alongside the gate but not part of it:
- accuracy, macro-F1, Brier and NLL;
- per class and per transform;
- 95% cluster-bootstrap CIs;
- the same metrics for Clef-flash on the same 193 cases, taken from the Phase 2 run.

Caveat stated in advance: with 193 cases (55 weakened) the CIs are wide. ECE on n = 193 has a bootstrap half-width of roughly ±0.04, so a point estimate near 0.10 is not decisive either way. The operator chose point-estimate gating.

## Quantisation fidelity check (decides how to read a FAIL)
In the same session and pipeline (nf4, fp16 compute, T4), **Clef-flash** scores 40 distill_dev cases drawn with seed 20261003. Its outputs are compared with the Phase 2 CPU fp32 run on the same cases.

| measure | flag threshold |
|---|---|
| argmax agreement | < 0.90 |
| mean \|Δp\| over the verdict vector | > 0.05 |
| ECE shift on the 40 cases | reported, not gated |

If either flag trips, 4-bit/fp16 measurably distorts Clef. A 27B FAIL would then be **inconclusive**, not a verdict on the model.

## Run safety (per KAGGLE_RESULT.md)
- **Disk, RAM, GPU, versions and bitsandbytes on sm_75 are checked in the first cells.** The run aborts early if fewer than 62 GB are free for the 56 GB download.
- **Two off-benchmark smoke cases run before any scoring.** The notebook asserts finite logits, probabilities that sum to 1, no layer offloaded to CPU, and a projected scoring time.
- **fp16 overflow fallback.** If the smoke cases give non-finite outputs, the notebook reloads with fp32 compute once, then aborts if that also fails.
- **Limits:** a hard stop at 4 h wall time, and results are written one case at a time.
