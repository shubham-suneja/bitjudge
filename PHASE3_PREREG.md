# Phase 3 (Lane A, as amended): pre-registration

Written 2026-10-03, after the operator chose **teacher A′** and **before** any Clef-27B call on GROUNDBENCH heldout_test or on RAGTruth.

## 0. Teacher selection record (post-hoc, dev-only)
**A′ = Clef-27B (nf4, fp16 compute, 2×T4) + frozen recalibration** (`teacher/recal_27b.json`, sha256 1b8c6955…, fit once by NLL on all 193 distill_dev cases: T = 0.321; offsets relative to grounded of weakened +6.87, unsupported +7.76, contradicted +7.65).
- **How it was chosen.** A′ was chosen *post hoc, on distill_dev only*, after probe B failed its pre-registered gate. The fallback rule in PROBE_B_PREREG predates A′ existing as an option.
- **Why it beat A.** On dev cross-fits A′ dominated A: accuracy 0.866 vs 0.789, weakened recall 0.81 vs 0.73.
- **Why this is legitimate.** No test data informed the choice. heldout_test and RAGTruth test are each touched once per model, and that touch is the reported result.

## 1. One-shot validation on GROUNDBENCH heldout_test (219 cases): STOP rule
Clef-27B scores heldout_test with the Phase 2 schema, and the frozen recalibration is applied unchanged.

**STOP and report, without starting teacher labelling, if ANY of these hold:**

| | condition | why this line |
|---|---|---|
| a | accuracy < 0.786 | a drop of more than 0.08 from the dev cross-fit (0.866); equals A's held-out 0.785, so A′ would not beat A |
| b | weakened recall < 0.60 | dev cross-fit was 0.81 |
| c | ECE > 0.12 | |
| d | on the 23 real bitdram cases in heldout_test, recalibrated accuracy is lower than raw by ≥ 3 cases | the failure mode flash+recal showed |

**Reported but not gated:** raw 27B metrics, 95% cluster-bootstrap CIs, per-transform results, and flag precision/recall at an 80%-grounded reweighting.

## 2. RAGTruth track (headline)
- **Protocol.** It must reproduce the Decision Index protocol behind the card numbers (Clef 79.4 / flash 35.6, F1 on the hallucinated class, response-level). The exact row set, state construction and question schema are pinned in `research/RAGTRUTH_PROTOCOL.md` *before* the first RAGTruth call. If that protocol cannot be recovered exactly, we use the full test split (2,700 responses) with a documented schema and **do not claim** reproduction of the card number.
- **Teacher (27B) metrics on RAGTruth test:**
  - F1 on the hallucinated class, at argmax / p > 0.5 per the Decision Index rule;
  - balanced accuracy, AUROC, ECE and Brier on the binary probability;
  - per-task breakdown (QA / Data2txt / Summary);
  - **a Clef-flash run on the same rows is included**, so the card numbers can be checked twice.
- **Binary-question recalibration** (the analogue of condition 3). This is a single temperature plus bias (Platt scaling), fit on a **RAGTruth TRAIN** held-aside slice of 300 responses, disjoint by `source_id` from the labelling corpus. It is never fit on test. Both raw and recalibrated figures are reported. **The headline teacher number is raw**, so it can be compared with the card.

## 3. Distillation corpus (public-first)
| component | n | state | question(s) | teacher target |
|---|---|---|---|---|
| RAGTruth TRAIN responses (stratified by task; sources disjoint from the Platt slice) | 5,000 | {source, response} | Decision Index binary question | Platt-recalibrated p(hallucinated) |
| RAGTruth TRAIN response sentences paired with their source | 3,500 | {claim, source_excerpt} | Phase 2 4-way verdict (+3 noul) | **frozen-recal** 4-way verdict |
| arXiv pool claims (`teacher_pool/pairs.jsonl`, public abstracts, programmatic edits), weakened/drop-caveat coverage | 1,500 | {claim, source_excerpt} | same as above | same as above |

About 85% of the corpus is RAGTruth (public). The arXiv slice is public text with our own perturbations, and its share is reported. No GROUNDBENCH source and no RAGTruth test source appear in training; this is asserted in code.

## 4. Student
- **Body.** microsoft/bitnet-b1.58-2B-4T, FROZEN, ternary weights as released.
- **Head.** A new joint head that mirrors Clef's architecture (width 1024, 2 routing and 4 decoder layers, 16 heads), trained in fp16/fp32.
- **Loss.** KL divergence to the teacher's **recalibrated** soft targets, at temperatures T ∈ {1, 2, 3, 4}. T is selected on GROUNDBENCH distill_dev plus a RAGTruth-train validation slice; test is never used.
- **Primary result: does calibration survive?** We compare student and teacher ECE / Brier on:
  - RAGTruth test (headline);
  - GROUNDBENCH heldout_test (secondary);

  with cluster-bootstrap CIs on the paired difference.
- **Also reported:** F1 / balanced accuracy, and CPU latency (bitnet.cpp if practical, otherwise an estimate).

## 5. Budget (GPU-h on the 2×T4 quota; cap 20 h; ~0.5 h already used this week)
| session | content | estimate |
|---|---|---|
| S1 | heldout validation (219) + 27B on RAGTruth test (2,700) + flash on RAGTruth test | ~3.6 |
| S2 | teacher labels (10,000) | ~9.1 |
| S3 | student cache + training + evals | ~2.5 |
| **total** | | **~15.2**; S3 is re-planned if S1/S2 overrun |

## 6. Claims discipline (amendment §4)
Bespoke-MiniCheck and MiniCheck already showed that small distilled grounding judges work. Our novelty claims are limited to:
1. a ternary BitNet body;
2. System One typed, calibrated output;
3. the measurement of whether calibration survives distillation onto that body.

We will not claim to be "first small grounding judge".

## Addendum A (2026-10-03, before the first RAGTruth call): RAGTruth protocol pinned
`research/RAGTRUTH_PROTOCOL.md` recovered the Decision Index 0.2.1 benchmark 59 protocol from the harness code, and we match it exactly:
- **Rows and source files:** all 2,700 RAGTruth test responses (943 hallucinated). Our `ragtruth/raw/` is byte-identical to the pinned commit c103204.
- **Request:** state `{"prompt": source_info.prompt, "response": response}`, with a noul question `q` whose instructions and criteria are quoted verbatim. Implemented in `ragtruth/di_adapter.py`, sha256 95648f14…, and asserted in-notebook.
- **Scoring:** predict hallucinated iff P(true) ≥ 0.5. The metric is F1 on the hallucinated class, pooled over all rows; accuracy is also reported.

Clef's card numbers (79.4 / 35.6) are **self-reported** by Cloudflare; they are not on the official board. Our 27B and flash runs on these rows are therefore an independent reproduction, and must be reported as such whether or not they match.

The distillation DI items (platt / val / resp_train) use the same adapter, on TRAIN rows only.

## Addendum B (2026-10-03 ~21:45Z, before any student GPU run): budget-driven S3 rules
**Budget facts.** Teacher labelling ran slower than projected. The smoke cases were 642 tokens; corpus states run 876–1,252. Claim labels took 7.64 GPU-h against 4.44 projected, and RAGTruth labels are on track for about 9.85. With probe and heldout (0.84), about **18.3 h** is spent, against the operator's ~20 h cap.

**Changes.**
1. **The flash RAGTruth cross-check is dropped from this week.** Its kernel was deleted about 2 min after starting. It would only re-verify flash's self-reported 35.6. The amendment requires the teacher and the student on RAGTruth, not flash, so it can run in a later week.
2. **S3 has a hard session budget of 1.6 GPU-h**, using both T4s in parallel (`student/run_student.py` stages).
3. **Body dtype rule.** fp16 is used for feature caching only if, on 50 train items, fp16 and fp32 final hidden states agree (minimum mean cosine > 0.995) **and** no fp16 output is non-finite. Otherwise everything is cached in fp32. Any item that is non-finite during caching is recomputed in fp32 on CPU.
4. **Train-set budget rule.** Val (RAGTruth val 300 + GROUNDBENCH distill_dev 193) and eval sets (RAGTruth test 2,700 + GROUNDBENCH 412) are always fully cached. Train items are cached in a seeded random order until each shard's budget is spent. Training uses exactly the cached items, a uniform random subsample if the budget binds, and the number is reported. **Nothing about the choice depends on teacher or student outputs.**
5. **Temperature sweep.** T ∈ {1,3} on GPU0 and {2,4} on GPU1. Training stops at the deadline minus the predict reserve. A temperature that receives zero optimiser steps is excluded from selection. Selection is still minimum val KL-to-teacher at T = 1, with no gold labels.

## Addendum C (2026-10-04 ~01:45Z): S3 v3 failure and the full-data rerun
- **v3 (1.73 GPU-h) produced no usable output.** My train-cache budget assumed val and eval caching would take 12 min; in fp32 it took 46 min per shard. Training therefore got zero steps. The untrained-head guard worked and nothing was selected. The fix is an absolute cache deadline (`run_student.py` stage_cache).
- **Measured facts reused, so not re-measured.** The fp16 BitNet body was non-finite on 50/50 agreement items. Per addendum B, the body dtype is **fp32**, and the agreement stage is not rerun.
- **Operator decision (2026-10-04): "Larger overrun, full data".** The session cap is 3.9 h (the AskUserQuestion option said about 3.4 h; the measured-throughput estimate is about 3.8 h, and the operator was told). The week total is about 24 of the 30 h quota.
- **All other rules are unchanged:** T sweep {1,2,3,4}, selection on val KL-to-teacher, the uniform-subsample rule if the deadline binds, and eval exactly as in §4.
