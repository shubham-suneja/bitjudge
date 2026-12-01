# Clef-flash baseline on GROUNDBENCH v1

**Date:** 2026-10-03 · **Model:** `Cloudflare/clef-flash` run locally in fp32 on CPU
(34 s per case, 914 tokens per case on average, 234 min in total) · **Benchmark:** GROUNDBENCH v1, 412 cases
(`groundbench/`) · **Protocol:** pre-registered in `groundbench/README.md` (hashes in `PREREG.sha256`)
· **Raw outputs:** `results/clef_groundbench.jsonl`, `results/clef_metrics.json`

## TL;DR

**Pre-registered teacher gate: FAIL.** ECE is 0.168, against a fail line of 0.15. Accuracy is 0.553, which clears the 0.55 fail line by only 0.003.

| metric (all 412) | value | 95% CI (cluster bootstrap over sources) |
|---|---|---|
| accuracy | **0.553** | 0.516 – 0.591 |
| macro-F1 | **0.573** | 0.536 – 0.609 |
| ECE (15 bins, top label) | **0.168** | 0.138 – 0.217 |
| Brier (multiclass, 0–2) | 0.608 | 0.569 – 0.648 |
| NLL | 1.025 | 0.967 – 1.090 |
| mean confidence | 0.687 | |
| majority-class baseline | 0.330 | |

**The failure has one dominant cause: Clef-flash cannot see overstatement.**
- It labels **122 of the 136 weakened claims "grounded"**. Weakened recall is 0.10.
- It is confidently wrong on them, at a mean confidence of 0.65–0.81 depending on the distortion type.
- It also accepts **31 of 78 plausible fabricated details** (absent_detail) as grounded.
- Where the claim and the source *conflict*, or the excerpt is *off-topic*, it is excellent. Contradicted precision is 0.98, unsupported precision is 0.98, and cross-source accuracy is 0.92.

The probability vector still carries the missing signal. **P(weakened) separates weakened from grounded with AUROC 0.81**, so the information is in the logits but the argmax is pinned to "grounded". A post-hoc 4-parameter recalibration fit on distill_dev lifts held-out test accuracy to 0.785. It has real limits (see §5), so it is not a free fix.

## 1. Per class

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| grounded | 0.373 | **1.000** | 0.543 | 98 | 263 |
| weakened | 0.452 | **0.103** | 0.168 | 136 | 31 |
| unsupported | 0.984 | 0.587 | 0.735 | 104 | 62 |
| contradicted | 0.982 | 0.743 | 0.846 | 74 | 56 |

Confusion matrix (rows are the truth, columns the prediction):

| | grounded | weakened | unsupported | contradicted |
|---|---|---|---|---|
| grounded | **98** | 0 | 0 | 0 |
| weakened | **122** | 14 | 0 | 0 |
| unsupported | 31 | 11 | 61 | 1 |
| contradicted | 12 | 6 | 1 | 55 |

64% of all predictions are "grounded". As a citation auditor, Clef-flash rubber-stamps.

## 2. Per transform (where it breaks)

| label / transform | n | acc | mean conf | mean p(true) | dominant prediction |
|---|---|---|---|---|---|
| grounded / paraphrase | 53 | 1.00 | 0.85 | 0.85 | grounded |
| grounded / verbatim_lift | 14 | 1.00 | 0.87 | 0.87 | grounded |
| grounded / synthesis | 13 | 1.00 | 0.84 | 0.84 | grounded |
| grounded / numeric_rounding | 18 | 1.00 | 0.73 | 0.73 | grounded |
| weakened / **drop_caveat** | 31 | 0.03 | 0.81 | 0.14 | grounded 30/31 |
| weakened / **subset_to_population** | 38 | 0.03 | 0.71 | 0.22 | grounded 37/38 |
| weakened / **aggregate_to_specific** | 8 | 0.00 | 0.78 | 0.16 | grounded 8/8 |
| weakened / best_case_as_typical | 11 | 0.09 | 0.71 | 0.25 | grounded 10/11 |
| weakened / correlation_to_causation | 11 | 0.09 | 0.65 | 0.26 | grounded 10/11 |
| weakened / strengthen_quantifier | 37 | 0.27 | 0.65 | 0.31 | grounded 27/37 |
| unsupported / cross_source | 26 | 0.92 | 0.66 | 0.64 | unsupported |
| unsupported / **absent_detail** | 78 | 0.47 | 0.49 | 0.33 | grounded 31/78 |
| contradicted / direction_reversal | 26 | 0.92 | 0.69 | 0.68 | contradicted |
| contradicted / negation | 9 | 0.89 | 0.76 | 0.75 | contradicted |
| contradicted / entity_swap | 18 | 0.67 | 0.69 | 0.50 | grounded 6/18 |
| contradicted / numeric_conflict | 21 | 0.52 | 0.56 | 0.37 | grounded 5, weakened 4 |

Reading:
- **Clef-flash judges topical support, not strength or scope.** Every weakened transform collapses to grounded, and the transforms that leave the wording mostly intact collapse the hardest: drop_caveat, subset_to_population, aggregate_to_specific.
- **It checks words better than numbers.** It catches a flipped direction (0.92) but misses a wrong number half the time (numeric_conflict 0.52), and it accepts invented specifics 40% of the time.
- **This matches Cloudflare's own model card.** Clef-flash scores 35.6 on RAGTruth hallucination F1, against 79.4 for the larger Clef. GROUNDBENCH reproduces that weakness independently.

## 3. Calibration

Reliability (top-label confidence vs accuracy, 15 equal-width bins; empty bins omitted):

| confidence bin | n | mean conf | accuracy |
|---|---|---|---|
| 0.27–0.33 | 6 | 0.32 | 0.50 |
| 0.33–0.40 | 26 | 0.37 | 0.35 |
| 0.40–0.47 | 29 | 0.43 | 0.55 |
| 0.47–0.53 | 36 | 0.50 | 0.47 |
| 0.53–0.60 | 34 | 0.58 | 0.65 |
| 0.60–0.67 | 42 | 0.64 | 0.48 |
| 0.67–0.73 | 41 | 0.70 | 0.54 |
| 0.73–0.80 | 40 | 0.77 | **0.25** |
| 0.80–0.87 | 92 | 0.83 | 0.66 |
| 0.87–0.93 | 66 | 0.89 | 0.73 |

- **Overconfident above 0.6.** The 0.73–0.80 bin is right only 25% of the time; it is mostly confident "grounded" calls on weakened claims.
- **Confidence barely buys accuracy.** Accuracy is 0.553 at 100% coverage, 0.573 at 80% and 0.597 at 50%; the area under the risk–coverage curve is 0.361.
- **Calibration is not uniformly bad.** On the real subset, ECE is 0.098.

## 4. Pre-registered subsets and secondary analyses

| subset | n | acc | macro-F1 | ECE | Brier |
|---|---|---|---|---|---|
| heldout_test | 219 | 0.525 | 0.537 | 0.168 | 0.622 |
| distill_dev | 193 | 0.585 | 0.612 | 0.170 | 0.591 |
| synthetic | 367 | 0.526 | 0.558 | 0.190 | 0.638 |
| **real** (bitdram claims) | 45 | **0.778** | 0.611 | 0.098 | 0.364 |
| real, high-confidence labels | 38 | 0.842 | 0.596 | 0.136 | 0.288 |
| without drop_caveat (audit-flagged) | 381 | 0.596 | 0.591 | 0.118 | 0.542 |
| **artifact-hard** (shallow probe wrong) | 143 | **0.622** | 0.602 | 0.138 | 0.518 |
| artifact-easy (shallow probe right) | 224 | 0.464 | 0.528 | 0.230 | 0.714 |

- **The real subset scores higher only because it is 62% grounded**, and Clef always says grounded.
  - On the 5 real weakened claims, Clef caught 1: the PuDGhost "~1e-6 BER as the operating point" claim.
  - It called **"SK Hynix MAJ3 97.91%" grounded at p = 0.84**, the exact distortion the ledger project exists to catch.
  - It called "Samsung DDR4 doesn't do MRA at all" grounded at 0.73.
  - It called "RACAM is the first in-DRAM bit-serial architecture" grounded at 0.90.
  - It called "DRAM Bender supports the U200" (not in the excerpt) grounded at 0.61.
  - It got 4 of 8 real unsupported and 2 of 4 real contradicted.
- **Clef is not riding surface cues.** It does *better* on the artifact-hard cases (0.62) than on the artifact-easy ones (0.46). The easy cases are largely weakened claims containing tell words, and Clef misses those anyway: weakened recall is 0.14 with tell words and 0.08 without.
- **Label noise does not explain the failure.** Removing the audit-flagged drop_caveat class lifts accuracy only to 0.596 and ECE to 0.118. The weakened failure persists across every other transform.
- **Problem flagging ranks well.** AUROC of 1 − p(grounded) for "is anything wrong with this citation" is **0.893**. AUROC of p(weakened) for weakened vs grounded is **0.815**.
- **The auxiliary questions add no signal beyond the verdict.** The pre-registered decision rule built from the yes/no questions scores 0.434, worse than the verdict argmax. `supported_as_stated` averages 0.87 on grounded vs 0.74 on weakened, so it shares the same blind spot (AUROC 0.79).
- **Temperature alone does not fix it** (exploratory). A single temperature fit on dev (T = 1.28) moves test ECE from 0.168 to 0.113 but leaves accuracy unchanged.

## 5. POST-HOC (not pre-registered): is the bias fixable with a cheap readout?

`posthoc_bias.py` fits a temperature plus per-class logit offsets (4 parameters) on **distill_dev** by NLL, then applies them unchanged to **heldout_test**. The splits are by source document.

| heldout_test | acc | macro-F1 | ECE | Brier | weakened recall |
|---|---|---|---|---|---|
| raw Clef | 0.525 | 0.537 | 0.168 | 0.622 | 0.06 |
| + dev-fit recalibration | **0.785** [0.742–0.833] | 0.794 [0.751–0.838] | **0.085** [0.067–0.139] | 0.326 | **0.73** |

- **The fitted parameters are extreme**, which says the logits are compressed toward "grounded". The temperature is T = 0.31 (a sharpening), and the offsets relative to grounded are +6.3 for weakened, +8.5 for unsupported and +7.7 for contradicted.
- **The result is not a lucky split.** Fitting on test and evaluating on dev gives 0.585 → 0.808.

Why this is **not** a free fix:
- **The real cases get worse,** dropping from 0.778 to 0.689. Recalibration starts flagging genuinely grounded bitdram claims as weakened (5 of 28), and it still calls the SK Hynix 97.91% claim grounded.
- **The offsets largely encode this benchmark's class mix** (33% weakened).
  - **At a realistic audit mix** (re-weighting the test cases to 80% grounded / 10 / 5 / 5), only **52%** of its "problem" flags are real problems, and 20% of grounded claims get flagged.
  - Flag recall is 0.87. That is a usable triage filter, not a trustworthy judge.
- **Both sides of the fit come from one authoring process.** Dev and test differ by source but were written the same way, by the same agents, so the offsets may not transfer to citations written by other people.

## 6. Comparison with the 4-case smoke test
The earlier smoke test (`memory/clef-local.md`) missed its weakened case by answering *contradicted* (0.456). Here weakened claims overwhelmingly become *grounded*. The schema and excerpt differ, and the smoke script was not kept, so the two are not directly comparable. The smoke test's reading that Clef is "confident when right" does not survive 412 cases.

## 7. Methods notes
- **Precision.** fp32 on CPU, because the Ryzen 3600 has no native bf16 and bf16 was 6× slower. Probabilities match bf16 to about 0.003 on the test record.
- **One forward pass per case** covering all four questions (`verdict` plus three yes/no questions), with the exact schema in `run_clef.py`. The schema was fixed before the run and not tuned.
- **Uncertainty.** All 95% CIs come from a cluster bootstrap over source documents (2,000 resamples), because cases sharing an excerpt are not independent.
- **What was done when.** Everything in §1–4 follows the pre-registration and its two timestamped addenda (artifact-hard subset; without_drop_caveat), both written before any Clef output was read. §5 is post-hoc and labelled as such.
