# bitjudge — STOP-GATE report (Phase 2 complete, Phase 3 NOT started)

**For:** operator (Hercules) → Shubham · **Date:** 2026-10-03
**Details:** [`CLEF_BASELINE.md`](CLEF_BASELINE.md) · benchmark: [`PHASE1_RESULT.md`](PHASE1_RESULT.md)

## Verdict: Clef-flash FAILS the pre-registered teacher gate

| gate (fixed before the run) | threshold | Clef-flash | |
|---|---|---|---|
| FAIL if accuracy < 0.55 | | 0.553 | cleared by only 0.003 |
| FAIL if ECE > 0.15 | | **0.168** [0.138–0.217] | **fails** |
| PASS needs acc ≥ .70, macro-F1 ≥ .65, ECE ≤ .10 | | 0.553 / 0.573 / 0.168 | no |

**What's wrong:** Clef-flash checks whether the source is *about* the claim, not whether it supports the claim *at that strength*.
- **Weakened:** 122 of 136 weakened claims are called "grounded" (recall 0.10), at 0.65–0.81 confidence.
- **Absent detail:** 40% of plausible-but-absent details are called "grounded".
- **The bitdram case:** it waves through the exact distortion that motivated the project, **"SK Hynix MAJ3 97.91%" → grounded, p = 0.84**.
- **Strengths:** contradictions and off-topic citations are caught with 0.98 precision.
- **Consistent with Cloudflare's own card:** Clef-flash RAGTruth 35.6 vs Clef 79.4.

**What's salvageable:**
- **The signal is in the logits.** P(weakened) ranks weakened above grounded with AUROC 0.81. "Anything wrong?" AUROC is 0.89.
- **A 4-parameter recalibration** fit on distill_dev lifts held-out test to **0.785 accuracy, ECE 0.085**. This is post-hoc and holds in both split directions.
- **Its limits:**
  - It **hurts the real bitdram cases** (0.78 → 0.69).
  - It still misses SK Hynix.
  - At a realistic 80%-grounded audit mix, **half its flags are false alarms**.
  - It is a triage filter, not a judge.

## Implication for Lane A
Lane A's headline question, "does calibration survive ternarization?", is a *teacher → student* comparison. It stays scientifically valid with any teacher whose soft targets carry signal, and Clef-flash's do. But a student distilled from raw Clef-flash would faithfully reproduce a judge that rubber-stamps overstatement. That is a well-measured result about a useless product. **The teacher choice decides whether Lane A produces something the ledger can use.**

## Options (operator decides)

| | option | cost / risk | what it buys |
|---|---|---|---|
| **A** | **Clef-flash + dev-fit recalibration as teacher.** Distil the recalibrated soft targets. | Cheapest; ready now. The recalibration is prior-dependent and fit on 193 synthetic cases; real-case accuracy drops. | Lane A runs as briefed. The student's ceiling is about 0.78 on GROUNDBENCH and weak on real citations. |
| **B** | **Full Clef (27B, Qwen3.8-27B base) as teacher.** | 55 GB in bf16: will **not** fit 2×T4 at fp16 and is impractical on this CPU. Needs 4-bit (~15 GB) across 2×T4, untested and with quantization risk to calibration. ~1 day to get working, then about 0.5–1 GPU-h to score GROUNDBENCH. | Its card shows RAGTruth 79.4 vs 35.6, the closest public proxy for this failure. It might simply pass. |
| **C** | **Claude-as-judge teacher** (the brief's fallback). | API cost for ~5–10K labels. Probabilities come from sampling or verbalised confidence, which is noisier than logits. **Contamination:** Claude agents authored GROUNDBENCH's synthetic claims, so Claude's score on it is optimistic. Would need a human-written or third-party slice first. | Probably the strongest judge. Weakest provenance for a "calibration survives" claim. |
| **D** | **Re-schema Clef-flash.** Decompose the verdict into checks for scope, quantity, conditions and attribution; tune on distill_dev; report on heldout_test once. | Cheap: CPU only, ~2 h per dev pass. Tuning on half the benchmark leaves a smaller test set. | Tests whether the blind spot is the prompt or the model. The auxiliary yes/no questions already share the blind spot (AUROC 0.79), so the odds are modest. |

**My recommendation: B as a bounded probe, with A as the fallback.**
1. Get Clef-27B running in 4-bit on Kaggle and score only distill_dev (193 cases). Gate: weakened recall ≥ 0.5 and ECE ≤ 0.10 raw.
2. If it passes, it becomes the teacher. A 27B → 2B ternary distillation is also a more interesting Lane A result.
3. If it fails or won't run, proceed with A and state its limits plainly in LANEA_RESULT.

C should wait until there's a non-Claude-authored test slice.

## Phase 3 blockers to know regardless of choice
- **Clef-flash does not fit a single T4.** It is 18 GB in bf16 against 14.6 GB, and the T4 lacks native bf16. Teacher labelling on Kaggle needs fp16 split across both T4s, or 8-bit, smoke-tested before spending quota. The 27B model needs 4-bit.
- **Teacher-label corpus.** The brief's 5–10K (state, question) pairs need a source pool disjoint from GROUNDBENCH's 81 source documents, so the held-out evaluation stays clean. Not yet built.
- **Kaggle quota:** 4.6 of 30 h used per the last harness report; re-check before any run.

## Status
Phase 1 ✅ · Phase 2 ✅ · **Phase 3 not started — awaiting operator decision on teacher (A/B/C/D).**
