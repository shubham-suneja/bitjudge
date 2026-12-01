# GROUNDBENCH v1

A labeled citation-grounding benchmark: each case is `(claim, source_excerpt) → verdict` with
verdict ∈ {**grounded**, **weakened**, **unsupported**, **contradicted**}, judged against the excerpt
only, at the strength the claim states. Built 2026-10-03 for the bitjudge project (teacher evaluation
for a BitNet-bodied System One judge). Rubric: [`AUTHORING.md`](AUTHORING.md).

> **Pre-registration.** Everything in the "Evaluation protocol" section below was written and frozen
> **before any model was run on the benchmark** (SHA-256 of this file, `AUTHORING.md` and
> `../run_clef.py` recorded with a timestamp in `PREREG.sha256` before the first Clef call). Clef's
> judge schema in `../run_clef.py` was fixed at the same time and is not tuned against results.

## Composition

**v1: 412 cases from 81 source documents** (full log: `build_log.txt`).

| | grounded | weakened | unsupported | contradicted | total |
|---|---|---|---|---|---|
| synthetic | 70 | 131 | 96 (70 absent_detail + 26 cross_source) | 70 | 367 |
| real | 28 | 5 | 8 | 4 | 45 (7 medium-confidence) |
| **total** | **98** | **136** | **104** | **74** | **412** |

Splits: heldout_test 219 cases / 44 sources; distill_dev 193 cases / 37 sources (hash split targets
60/40 by source; realised 54/46). 9 drafted claims excluded at review (`specs/exclusions.json`).

| subset | how labels arise | sources |
|---|---|---|
| **synthetic** | **true by construction**: each claim applies one named transform to its excerpt (taxonomy in AUTHORING.md); `rationale` records the span and change | recent arXiv abstracts (Sept–Oct 2026, 7 fields, after Clef's release data) + verbatim excerpts of our own result write-ups (kaggle-harness, flyspeak, flyevo, flyevo2, bitdram) |
| **synthetic / cross_source** | programmatic: a grounded claim from source A paired with the excerpt of a different same-domain source B → unsupported | same |
| **real** | hand-labelled: claims our bitdram documents (PHASE0_RESEARCH, LEDGER_GROUNDING, ERROR_PARAMS, SIM_RESULTS) actually made, paired with the most relevant passage of the source they cite; `confidence` high/medium + note per case | PULSAR (full text), PuDGhost (full text), and 9 cited arXiv abstracts |

Transforms (per AUTHORING.md): grounded = verbatim_lift / paraphrase / numeric_rounding / synthesis;
weakened = drop_caveat / strengthen_quantifier / aggregate_to_specific / subset_to_population /
best_case_as_typical / correlation_to_causation; contradicted = negation / direction_reversal /
numeric_conflict / entity_swap; unsupported = absent_detail / cross_source.

**Authoring process.** Synthetic claims were drafted by 5 parallel LLM agents (Claude) under the frozen
rubric, each instructed to re-check its own labels adversarially, then **every** drafted claim was
reviewed by me against its excerpt. Claims whose label I would not defend were excluded
(`specs/exclusions.json`, with reasons) rather than relabelled. Real-seed labels are mine.

**Splits (fixed before any model run).** Each *source document* is assigned to `heldout_test` (60%) or
`distill_dev` (40%) by a seeded hash of its id; every case inherits its excerpt's split, and
cross_source pairs are drawn only within one split. Phase 3 must tune only on `distill_dev` and report
on `heldout_test`.

## Files

| file | content |
|---|---|
| `groundbench.jsonl` | the benchmark: `id, source_id, excerpt_source_id, claim, excerpt, label, transform, subset, domain, split, rationale, label_confidence` (+ `origin, real_id` for real cases) |
| `sources.jsonl` | one row per source document: id, domain, reference, split |
| `AUTHORING.md` | frozen labeling rubric and transform taxonomy |
| `specs/*.jsonl` | authored transform specs (synthetic); `specs/exclusions.json` review exclusions |
| `real_seed.py` | real seed set: verbatim excerpt cuts (by marker) + hand labels with notes |
| `sources/` | raw fetched HTML/XML/PDF-text (`raw/`) and extracted `abstracts.jsonl` |
| `fetch_sources.py`, `build.py` | reproducible fetch + assembly (seed 20261003) |
| `artifact_probe.py` | shallow-feature probes for generator artifacts |
| `SPOTCHECK.md` | independent 30-case label audit |

Build: `python3 build.py` (deterministic given `specs/` and `sources/`).

## Evaluation protocol (PRE-REGISTERED)

**Judge input.** state = `{"claim": ..., "source_excerpt": ...}`; one `choice` question `verdict` over
the four labels with the rubric definitions as option descriptions, plus three auxiliary `noul`
questions in the same forward pass (`supported_as_stated`, `conflicts`, `same_subject`). Exact text in
`../run_clef.py`. The verdict question is primary.

**Primary metrics** (all cases; then `heldout_test`, `synthetic`, `real` separately):
1. Accuracy (4-way, argmax).
2. Macro-F1 over the four classes, and per-class precision / recall / F1.
3. **ECE**: top-label expected calibration error, 15 equal-width confidence bins.
4. **Brier**: multiclass, Σ_k (p_k − y_k)², averaged over cases (range 0–2).
5. NLL of the true label.
6. Reliability-diagram data (per bin: n, mean confidence, accuracy).

**Uncertainty.** 95% intervals by **cluster bootstrap over source documents** (2,000 resamples, seed
20261003) — cases sharing an excerpt are not independent, and treating them as such would be
pseudo-replication.

**Breakdowns.** Per transform type (accuracy, mean confidence, mean p(true label), predicted-label
distribution), per domain, real vs synthetic, real high-confidence only, confusion matrix.

**Secondary (pre-registered, reported but not used for the gate).**
- AUROC of 1 − p(grounded) for flagging any problem (weakened ∪ unsupported ∪ contradicted vs grounded).
- AUROC of p(weakened) for weakened vs grounded.
- Selective prediction: accuracy at 100/80/50% coverage by confidence; area under risk–coverage.
- Hierarchical rule from the noul answers: conflicts≥.5 → contradicted; else supported_as_stated≥.5 →
  grounded; else same_subject≥.5 → weakened; else unsupported.
- *Exploratory:* a single temperature fit on `distill_dev` (NLL), applied to `heldout_test` — is any
  miscalibration fixable by one scalar?

**Baselines.** Majority class; artifact probes (below).

**Teacher stop-gate thresholds** (overall, point estimates; decided before running):
- **PASS** (trustworthy teacher for Lane A): accuracy ≥ 0.70 **and** macro-F1 ≥ 0.65 **and** ECE ≤ 0.10.
- **FAIL** (reconsider teacher, e.g. Claude-as-judge): accuracy < 0.55 **or** ECE > 0.15.
- **MARGINAL**: anything else — proceed only with operator sign-off and the failure modes named.
- Regardless of the gate, weakened-class recall is reported prominently: it is the load-bearing class.

**Generator-artifact probes** (`artifact_probe.py`, synthetic subset, 5-fold GroupKFold by source):
(A) claim-only bag-of-words; (B) shallow claim–excerpt features (length, word/bigram overlap, numbers
absent from the excerpt, negation and quantifier word counts); (C) A+B. **Flag** if A ≥ 0.45 accuracy
(labels inferable without the source) or B/C ≥ 0.60 (benchmark solvable by surface features).

**Addendum — written after the artifact probe ran and BEFORE any Clef output existed (2026-10-03).**
On the synthetic subset both probe flags tripped, narrowly: claim-only A = 0.455 (flag 0.45), shallow
B = 0.602 / C = 0.610 (flag 0.60); majority class 0.357. On all cases (with real seeds) no flag trips
(A 0.410, C 0.592). Diagnosis: (i) **unsupported** is separable by low claim–excerpt overlap (82/96
recall; cross_source 96%) — largely intrinsic to the class, since an unsupported claim *is* content the
excerpt lacks; (ii) **weakened** carries a lexical tell (quantifier/generalisation words: "generally",
"across", "any", "optimal"; mean 0.37 per claim vs ≈0.05 elsewhere); (iii) grounded vs contradicted is
**not** surface-separable (probe B: direction_reversal 4%, numeric_conflict 17%, entity_swap 17%).
Claims were not rewritten (that would be post-hoc and done by the same authors). Instead two analyses
are added, reported next to the primary metrics: (1) the **artifact-hard subset** — synthetic cases
that the 5-fold out-of-fold probe C misclassifies (`artifact_probe_oof.jsonl`, n = 143 of 367), with
the **artifact-easy** complement; (2) weakened recall split by presence of tell words (regex in
`../evaluate.py`). A judge whose accuracy collapses on artifact-hard cases is riding surface cues.

**Label-noise audit.** 30 synthetic cases sampled at random (seed 20261003) re-labelled blind (label
hidden) against the rubric; any transform type with >10% disagreement is flagged in `SPOTCHECK.md`.
