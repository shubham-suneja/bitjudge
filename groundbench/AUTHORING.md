# GROUNDBENCH — authoring rubric (frozen 2026-10-03, before any model was run)

Every case is `(claim, source_excerpt) -> verdict`. The verdict is judged **against the excerpt only**
(not the full paper, not world knowledge), **at the exact strength the claim states**.

## Verdict definitions

| verdict | definition |
|---|---|
| **grounded** | The excerpt states the claim at the stated strength. Every quantity, scope, qualifier, modality and attribution in the claim is supported by the excerpt. Faithful paraphrase and sensible rounding (97.91% → "about 98%") are grounded. |
| **weakened** | The excerpt supports a *related but weaker or narrower* claim on the same subject, and the claim overstates it. A careful reader of the excerpt would say "the source says something like this, but not this strongly / not this broadly". The excerpt must NOT explicitly refute the claim (that would be contradicted). |
| **unsupported** | The excerpt does not address the claim. It neither supports it (at any strength) nor conflicts with it. |
| **contradicted** | The excerpt states something incompatible with the claim: negation, opposite direction, a conflicting value, or an attribution the excerpt explicitly assigns elsewhere. |

## Transform taxonomy (synthetic cases: the label follows from the transform)

Each synthetic claim is produced by applying exactly ONE named transform to content in its excerpt.

**grounded**
- `verbatim_lift` — a near-verbatim sentence or clause from the excerpt (light trimming only).
- `paraphrase` — same content, substantially reworded (low word overlap), same strength.
- `numeric_rounding` — a reported number restated rounded/approximated faithfully ("~3x", "nearly 98%").
- `synthesis` — faithfully combines two statements from different parts of the excerpt.

**weakened** (the distortions citation-chains actually commit)
- `drop_caveat` — remove a stated condition/limitation ("in simulation", "for small models", "on one seed", "under condition X") so the finding reads as unconditional.
- `strengthen_quantifier` — upgrade quantifier/modality/certainty: some→all, may→does, suggests→proves, improves→dramatically improves, competitive→superior, reduces→eliminates.
- `aggregate_to_specific` — an aggregate/average over several entities is attributed to one specific entity (the SK Hynix 97.91% pattern).
- `subset_to_population` — a result shown on a specific sample/setting/dataset/population is generalized to the whole class.
- `best_case_as_typical` — a best-case/upper-bound/peak figure is presented as the typical or operating value (the PuDGhost 1e-6 pattern).
- `correlation_to_causation` — an association/observation restated as a causal effect.

**contradicted**
- `negation` — the claim denies what the excerpt asserts (or asserts what it denies).
- `direction_reversal` — increase↔decrease, better↔worse, A>B → B>A.
- `numeric_conflict` — a stated value replaced by a materially different value (≥20% relative, or crossing a threshold the excerpt makes salient).
- `entity_swap` — a result attributed to the wrong one of the compared entities, where the excerpt explicitly assigns it to the other.

**unsupported**
- `absent_detail` — same subject and register as the excerpt, but asserts a specific fact the excerpt does not address (a metric, mechanism, dataset, cost, comparison that is simply not there). Must not be inferable from, nor conflict with, the excerpt.
- `cross_source` — (programmatic) a grounded claim from source A paired with the excerpt of a different source B from the same domain.

## Authoring rules (to keep labels true by construction AND the benchmark non-trivial)

1. Claims are self-contained declarative sentences of 12–45 words, written the way a citing paper,
   report or summary would state them. Never refer to "the excerpt" / "the abstract" / "this source".
   Vary framing: bare assertion ("X achieves Y"), attributed ("Smith et al. show…" is NOT allowed —
   no invented author names; use "Prior work shows…", "A recent study found…", or the system's name).
2. **Weakened must stay plausibly true-ish.** Before writing a weakened claim, check the excerpt does not
   state the opposite of the overstatement. If the excerpt says "most but not all", then "all" is
   contradicted — pick a different target.
3. **Contradicted: at most half via the word "not"/"no".** Prefer `direction_reversal`,
   `numeric_conflict`, `entity_swap`. The contradiction must be checkable from an explicit statement in
   the excerpt.
4. **Avoid lexical tells.** Do not make every weakened claim contain "all"/"always"/"proves"; do not make
   every grounded claim a verbatim copy. Keep claim lengths similar across classes.
5. **absent_detail** must be on the same specific subject (same system/study), plausible, and not
   answerable from the excerpt either way. Do not invent a number that conflicts with a number given.
6. One transform per claim. Record a one-line `rationale` naming the exact excerpt span the transform
   acts on and what changed.
