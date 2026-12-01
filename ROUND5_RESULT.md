# bitjudge round 5: closed before launch, on the mandatory dtype smoke

**Date:** 2026-10-13 · **Authorisation:** Shubham, 2026-10-10 17:41 CEST ("Let's get on with round 5"), strictly under REVIEW_EXTERNAL §C3 · **Decision to close:** Shubham, 2026-10-13, after seeing the smoke result below · **Instances created: none. GPU spend: none.** · **Evidence:** `results/round5_dtype_smoke.json`, `results/round5_ppl_check.json`, `results/round5_ppl_variants.log` · **Code:** `student/r5_student.py`, `student/r5_dtype_smoke.py`, `student/r5_ppl_check.py`, `student/r5_ppl_variants.py`

## Scope vocabulary (REVIEW_EXTERNAL §B1)
- **Q2a:** does a ternary-*trained* model calibrate worse than an identically fp-*trained* twin? **Unanswerable here and out of scope.** It needs pretraining twins that only the model's authors could produce.
- **Q2b:** given this QAT checkpoint, does the ternarised forward pass calibrate worse than the bf16 master-weights forward? This was the planned round-5 headline.
- **Q2c:** does a ternary-bodied student calibrate worse than a practical fp alternative of similar capability? Rounds 2–4 answer it descriptively (ROUND4_RESULT).

## Verdict: Q2b is closed as not answerable with this artifact. The project ends here (no round 6, by construction).
REVIEW_EXTERNAL §C3.4 made a dtype smoke of the bf16 arm mandatory before launch. It found that **the published bf16 master weights of BitNet b1.58 2B4T are not a functioning language model once the quantizer is removed.** So the control that Q2b requires, a competent full-precision forward of the same checkpoint, does not exist for this model.

C3.1 had pre-agreed this as the terminal conclusion for a bf16 gate FAIL: *"QAT master weights do not function as a competent fp student body at this recipe; Q2b closed as not answerable with this artifact."* Here it is reached before any training, on stronger evidence: the body is not a language model at all. Q2b is not answered in either direction. **Nothing in this round says calibration survives or degrades.**

## Evidence (CPU, fp32; master weights `microsoft/bitnet-b1.58-2B-4T-bf16` @ `2766813`, MIT licence)

**1. Same checkpoint.**
- Load reports show 0 missing, unexpected or mismatched keys, and the tokenizer ids are identical.
- Passed through the repo's own online quantizer, the master weights reproduce the packed ternary release: perplexity **40.82 vs 41.15**, and the same greedy answer ("The capital of France is Paris.").
- On 50 st_train items, the mean per-token cosine of the layer-15 residual against the packed release is **0.971**.

**2. Without the quantizer, it is not a language model.** All runs below use the same 1,024 tokens.

| forward pass | perplexity |
|---|---|
| packed ternary release | 41.15 |
| master, ternary weights + int8 activations | 40.78 |
| master, ternary weights, fp32 activations | 40.92 |
| master, fp weights, int8 activations | 18,571.86 |
| **master, unquantized (the planned bf16 arm)** | **18,031.41** |

- Greedy generation from the unquantized master is " and and and …".
- **The collapse comes from the weight ternariser alone.** Activation quantisation changes perplexity by under 0.2 in either direction.
- **The latent weights are far from what the network computes with.** Across all 210 decoder projection matrices, ‖W − ternary(W)‖ / ‖W‖ has mean 0.724 (range 0.623–0.932).

**3. The planned features differ a lot.** On 50 items, the mean per-token cosine between unquantized and ternary residuals at d\* = 15 is **0.437** (min 0.025).

**4. dtype smoke as specified (C3.4) passes.**
- **fp16:** non-finite on **50/50** items, since residual |max| reaches 1.6e5, beyond the fp16 limit of 65,504. The FOLLOWUP_BRIEF §2 agreement rule therefore forbids fp16, and the arm would have run in fp32.
- **fp32:** finite on all 50 items, both at d\* and through d\*+2.
- So the smoke did not fail on numerics. The decision to close rests on finding 2, which the smoke was extended to check.

**Disclosed instrument change.** After a 2-item trial, the smoke's identity criterion was changed from per-token *min* cosine to *mean* cosine (> 0.95). The trial showed mean 0.97 alongside min 0.34, with the min set by a few outlier tokens. Both values are recorded. This criterion is a sanity instrument, not a decision rule.

## How this reads against the round-5 conditions
| C3 condition | status |
|---|---|
| 1. terminal decision table hashed before any instance | No ROUND5_BRIEF was hashed, because no instance was ever created. The C3.1 terminal row for "bf16 arm not competent" is the conclusion adopted. |
| 2. both arms paired per instance | moot (not launched) |
| 3. scope lock (Q2a/b/c) | applied in this document; Q2a is out of scope |
| 4. dtype smoke before launch | **done; it is what closed the round** |
| 5. d\* = 15 reuse | moot. The forked code (`r5_student.py`) carries d\* = 15 for the new arm. |
| 6. no live amendments | none (nothing ran) |
| 7. hard stop, no round 6 | **in force.** The blog and the paper are the terminal deliverables. |

## What this does and does not mean
- **For this checkpoint, there is no full-precision original to compare against.** The ternary network is the only functioning model the published weights define. The bf16 file holds latent QAT parameters that are meaningful only through the ternariser, consistent with the model card's "use this only for training or fine-tuning".
- **"Does calibration survive ternarisation?" is therefore ill-posed for this checkpoint as Q2b.** Only Q2c, the comparison against a different practical fp model, is answerable, and rounds 2–4 answer it descriptively.
- **We tested one QAT checkpoint.** That latent weights of absmean-ternary QAT models are *generally* non-functional without the quantizer is a plausible hypothesis, not a finding of this project.
- **Not claimed:** that ternarisation preserves, improves or degrades calibration in any sense (Q2a or Q2b).

## Also done this round (REVIEW_EXTERNAL §D)
- **D1, D2:** ROUND4_RESULT.md errata. The 5-of-8 count is corrected, and the CI half-widths now read ±0.0155 / ±0.0162. The pre-errata copy is kept as `ROUND4_RESULT.md.pre-errata`.
- **D3:** the GROUNDBENCH heldout accuracy and the exploratory Platt ECE are recomputed per seed from the raw predictions (`round4_appendix.py` → `results/round4_metrics_appendix.json`). Values: 0.3773 / 0.4349 and 0.0148 / 0.0243.
- **Still open, for blog and paper drafting:** D4 (overlap sentence), D5 ("no confidence interval", not "no estimate"), D6 (drop the R3 seed-0 ECE pair from the blog), D7 ("Platt-recalibrated teacher" wording).
