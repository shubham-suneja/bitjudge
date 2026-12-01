# bitjudge Phase 1: GROUNDBENCH v1

**Date:** 2026-10-03 · **Deliverable:** `groundbench/` (README with pre-registration, JSONL, generator code, audit)

## TL;DR
- **412 cases from 81 source documents.** The weakened class has 136 cases (the brief asked for at least 80). Classes: grounded 98 / weakened 136 / unsupported 104 / contradicted 74.
- **Most labels are true by construction.** 367 cases are synthetic: each claim applies one named transform to its excerpt. There are 16 transform types, so results can be broken down by distortion type. The other 45 cases are real claims that our bitdram documents made about the sources they cite; I labelled those by hand, 7 at medium confidence.
- **Sources mostly post-date Clef** (Sept–Oct 2026 arXiv, 7 fields). The rest are verbatim excerpts of our own result write-ups. Recall of the excerpt is therefore unlikely to help the judge.
- **Pre-registered before any model ran.** This covers the metrics, the stop-gate thresholds and the judge schema. Evidence: SHA-256 hashes with timestamps in `groundbench/PREREG.sha256`.
- **Splits are by source document** (heldout_test 219 / distill_dev 193). They are fixed now so that Phase 3 cannot leak data between them.

## Validation (adversarial)
1. **Full human review** of all 342 drafted synthetic claims. 9 were excluded for label ambiguity, none relabelled (`specs/exclusions.json`).
2. **Blind 30-case audit:** 28/30 agreement (93%). Both disagreements were **drop_caveat**, which is flagged at over 10% label noise (`SPOTCHECK.md`). Every other transform agreed 27/27. The annotator was the same model family as the authors, so treat 93% as an upper bound.
3. **Generator-artifact probes** (shallow logistic regression, grouped 5-fold by source). On the synthetic subset both pre-registered flags trip, narrowly: claim-only 0.455 (flag at 0.45), shallow 0.610 (flag at 0.60); the majority-class baseline is 0.357. The causes:
   - unsupported claims have low word overlap with the excerpt (mostly intrinsic to the class);
   - weakened claims overuse generalising words such as "generally", "across", "any" (an authoring tic).

   Grounded vs contradicted is not separable at surface level (direction_reversal 4%). Mitigation, pre-registered before Clef ran: report results separately on the **artifact-hard** subset (143 cases the probe misclassifies) and on weakened claims with and without the tell words.

## Side findings from building the real seed set (relevant to the ledger project)
- **A second aggregate→specific distortion in bitdram PHASE0 that the ledger pass missed.** "SK Hynix MAJ7 29.28%" is in fact PULSAR's average over all 21 modules, Micron included, the same error pattern as the 97.91% case.
- **The ledger's "worst-case BER ~1.3e-3" is not a measured value.** It is derived by multiplying PuDGhost's 1.3·10³× *ratio* by an assumed 1e-6. ERROR_PARAMS's "MAJX −4.25% over 50→90 °C" conflicts with the SiMRA abstract's "at most 2.13%".

## Known limitations
- Synthetic claims were drafted by Claude agents. A Claude-family judge may find them stylistically familiar. This does not affect Clef (Qwen-based), but it does affect any later Claude-as-teacher comparison.
- The real subset is small (45) and grounded-heavy (28): it serves an ecological check, not a calibration estimate.
- `drop_caveat` labels are soft (see audit).
