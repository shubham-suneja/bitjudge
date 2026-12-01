# Teacher-label source pool (Phase 3), disjoint from GROUNDBENCH

Built 2026-10-03 on CPU, while probe B ran on Kaggle. Phase 3 needs it whichever teacher is chosen.

## Sources: `pool_abstracts.jsonl`, 8,066 arXiv abstracts
- **Fetch:** arXiv OAI-PMH bulk metadata (`fetch_pool.py`; raw XML kept in `raw/`). Sets cs, eess, q-bio, stat, physics:physics and math, with datestamps 2026-09-01 to 2026-10-02.
- **Filter:**
  - only new submissions, `26(09|10).*`, which matches GROUNDBENCH's time window (after Clef was trained);
  - abstracts of 100–320 words.
- **Disjointness:** asserted in code. **No pool id equals any arXiv id fetched for GROUNDBENCH**, whether a used source, a real-seed citation, or an abstract judged unsuitable (80 ids excluded). The pool also contains none of our own result write-ups, so GROUNDBENCH's `own-results` documents stay unseen too.
- **Field mix by first category:** cs 2131, physics 1474, eess 1456, math 1205, stat 926, cond-mat 251, q-bio 250, other 373.

## Pairs: `pairs.jsonl`, 10,000 (claim, excerpt) pairs from 6,106 abstracts (at most 2 per abstract)

These pairs need **teacher labels**, not ground truth: the student learns the teacher's soft distribution. `make_pairs.py` is programmatic, uses no LLM, is seeded with 20261003, and balances generator kinds by quota:

| kind | n | mimics |
|---|---|---|
| sentence_in | 1635 | grounded (verbatim) |
| sentence_removed | 1635 | absent_detail (same topic, the claim's sentence deleted from the excerpt) |
| cross_abstract | 1234 | cross_source |
| quantifier_up | 1235 | strengthen_quantifier (may→will, suggests→proves, some→all, …) |
| comparative_flip | 1235 | direction_reversal |
| clause_trim | 1035 | drop_caveat (trailing in/under/for/when… clause removed) |
| number_shift | 1035 | numeric_conflict (one number ×0.4/0.5/2/3) |
| scope_general | 835 | subset_to_population (appended generalising phrase) |
| upto_drop | 121 | best_case_as_typical ("up to N" → "N"; rare in the source sentences) |

Abstracts that are mostly formulae (more than two `$` signs) are dropped, because GROUNDBENCH sources are prose.

## Known limitations (decide before Phase 3 labelling)
1. **Programmatic perturbations are cruder than GROUNDBENCH's claims.** They are single-token edits, sometimes ungrammatical ("e.g.."), with no paraphrase. A student distilled only on these may not transfer to natural overstatements. This is exactly the class the teacher must handle.
2. **There are no paraphrased grounded claims.** Every grounded-like claim is verbatim, so a student could learn "verbatim ⇒ grounded".
3. **Suggested Tier 2 (not built; needs a go-ahead because it costs agent tokens):** ~300 pool abstracts × 5 claims written under `groundbench/AUTHORING.md` by agents, about 1,500 natural pairs, mixed into the 10K. Labels would still come from the teacher, so the authoring "labels" are used only for auditing.
4. **The teacher-labelling cost is not yet measured.** At Clef-flash's ~34 s/case on CPU, 10K pairs would take ~4 days, which is not viable; labelling must run on Kaggle. Throughput will be known from probe B's per-case timing on 2×T4.
