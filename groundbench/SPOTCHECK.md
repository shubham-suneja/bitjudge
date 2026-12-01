# GROUNDBENCH label audit

Two layers, both done before any Clef output was read.

## 1. Full review (labels visible)
I read every drafted synthetic claim (5 batches, 342 claims) against its excerpt. I excluded 9 claims
whose label I would not defend, and relabelled none. The exclusions and the reason for each are in
`specs/exclusions.json`:

| transform | excluded |
|---|---|
| drop_caveat | 6 |
| subset_to_population | 2 |
| correlation_to_causation | 1 |

## 2. Blind 30-case audit (labels hidden)
- **Sample:** 30 synthetic cases drawn with seed 20261003 (`spotcheck_sample.py`).
- **Annotator:** a fresh agent given only the verdict definitions and the (claim, excerpt) pairs, with no access to labels, transforms or the repo.
- **Caveat on independence:** the annotator is the same model family (Claude) as the authors, so its errors may be correlated with theirs. Agreement is an upper bound on what an independent human audit would find.

**Agreement: 28/30 (93.3%).** Both disagreements were weakened cases created with drop_caveat, which the annotator labelled grounded:

| n | claim (abridged) | dropped caveat | annotator |
|---|---|---|---|
| 10 | HC-DLM beats discrete and continuous diffusion LMs on Sudoku, Countdown and LM1B | "at matched model size" | grounded, high |
| 20 | TinyProbe stack reaches 16.0 Hz, ~90% of the theoretical maximum | "MCU-scheduled, 75-shot blocks" | grounded, high |

| transform | sampled | disagreements | rate |
|---|---|---|---|
| **drop_caveat** | 3 | 2 | **67%: FLAGGED (>10%)** |
| all other transforms | 27 | 0 | 0% |

**Interpretation.** drop_caveat is the noisiest transform. Whether an omitted condition is load-bearing
is a judgment call, and the review exclusions point the same way (6 of 9 were drop_caveat). Every other
transform type agreed 27/27 in the sample. The sample is small: 3 drop_caveat cases cannot estimate a
rate precisely. Even so, two independent signals agree.

**Consequence (fixed before reading Clef output):**
- The benchmark is not edited after freezing.
- `evaluate.py` reports a sensitivity subset `without_drop_caveat` (412 − 31 = 381 cases).
- A judge's errors on drop_caveat cases may partly be label noise, not judge error. Any distillation or teacher conclusion that hinges on the drop_caveat class should be treated as soft.
