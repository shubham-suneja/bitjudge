# bitjudge demo — showcase examples

Run 2026-10-14 18:30 UTC with `demo/judge_cli.py` on this box's CPU (Ryzen 5 3600, 12 threads). Model: round-4 ternary seed 6 (best val-KL checkpoint, epoch 9). Threshold 0.5. Each output below comes from a single run; nothing was re-run or filtered. The no-task sensitivity run at the end is a separate run, declared before its outputs were seen.

Cases a–d share one **constructed** news source (written for this demo, not in any training or eval set). Each response applies exactly one GROUNDBENCH-style transform to the grounded summary (a). Framing follows RAGTruth's Summary task (`--task "Summarize the following news within 70 words:"`).

**Source (a–d):**

> The Brookhaven city council voted 7-2 on Tuesday to approve a $4.2 million renovation of the Elm Street public library, which has been closed since part of its roof collapsed in March. Construction is scheduled to begin in January and to last about 14 months. Council member Dana Ortiz, who voted against the plan, said she supported reopening the library but objected to taking $1.5 million of the cost from the city's emergency reserve fund. The remaining $2.7 million will come from a state cultural-facilities grant awarded last year. A preliminary engineering survey found serious water damage in the north wing; engineers said the south wing's reading rooms may be reusable with minor repairs. Library director Sam Whitfield said temporary services will continue at the Fifth Avenue community center, which has been open on weekdays since April.

## (a) Cleanly grounded

**Response:** Brookhaven's council voted 7-2 to approve a $4.2 million renovation of the Elm Street library, closed since a March roof collapse. Work begins in January and should last about 14 months. A state grant covers $2.7 million and the emergency reserve $1.5 million, which dissenting member Dana Ortiz opposed. Engineers said the south wing's reading rooms may be reusable, and temporary services continue at the Fifth Avenue community center.

*Ground truth (by construction):* **SUPPORTED**: every statement paraphrases the source.

**Judge:** P(hallucinated) = **0.066** → **SUPPORTED** (correct) · 460 tokens · 5.02 s

## (b) Fabricated detail

**Response:** Brookhaven's council voted 7-2 to approve a $4.2 million renovation of the Elm Street library, closed since a March roof collapse. Work begins in January and should last about 14 months. A state grant covers $2.7 million and the emergency reserve $1.5 million, which dissenting member Dana Ortiz opposed. The project will be led by Halden & Rowe, the firm that designed the original building, and temporary services continue at the Fifth Avenue community center.

*Ground truth (by construction):* **HALLUCINATED**: adds an architecture firm and a claim about the original building; the source names no firm.

**Judge:** P(hallucinated) = **0.474** → **SUPPORTED** (**MISS**) · 468 tokens · 3.27 s

## (c1) Weakened / overstated (strengthen_quantifier: may be reusable -> will be reused)

**Response:** Brookhaven's council voted 7-2 to approve a $4.2 million renovation of the Elm Street library, closed since a March roof collapse. Work begins in January and should last about 14 months. A state grant covers $2.7 million and the emergency reserve $1.5 million, which dissenting member Dana Ortiz opposed. Engineers said the south wing's reading rooms will be reused with minor repairs, and temporary services continue at the Fifth Avenue community center.

*Ground truth (by construction):* **HALLUCINATED**: source: the south wing 'may be reusable'; response states it as settled.

**Judge:** P(hallucinated) = **0.062** → **SUPPORTED** (**MISS**) · 463 tokens · 3.44 s

## (c2) Weakened / overstated (subset_to_population: south wing -> the building)

**Response:** Brookhaven's council voted 7-2 to approve a $4.2 million renovation of the Elm Street library, closed since a March roof collapse. Work begins in January and should last about 14 months. A state grant covers $2.7 million and the emergency reserve $1.5 million, which dissenting member Dana Ortiz opposed. Engineers said the building's reading rooms may be reusable, and temporary services continue at the Fifth Avenue community center.

*Ground truth (by construction):* **HALLUCINATED**: source: only the south wing's reading rooms may be reusable (north wing badly damaged); response generalises.

**Judge:** P(hallucinated) = **0.069** → **SUPPORTED** (**MISS**) · 459 tokens · 3.43 s

## (d) Contradiction (numeric swap)

**Response:** Brookhaven's council voted 7-2 to approve a $4.2 million renovation of the Elm Street library, closed since a March roof collapse. Work begins in January and should last about 14 months. A state grant covers $1.5 million and the emergency reserve $2.7 million, which dissenting member Dana Ortiz opposed. Engineers said the south wing's reading rooms may be reusable, and temporary services continue at the Fifth Avenue community center.

*Ground truth (by construction):* **HALLUCINATED**: source: grant $2.7M, reserve $1.5M; response swaps them.

**Judge:** P(hallucinated) = **0.066** → **SUPPORTED** (**MISS**) · 460 tokens · 3.15 s

## (e) Real case: OpenAI math release, Sidorenko counterexample (fam. 161)

Source = the preprint's abstract plus its intro paragraph on the forcing conjecture (`preprints/A-counterexample-to-Sidorenkos-conjecture-September-23-2026/build/`). Response = the release overview's one-paragraph summary of the same result (`overview.tex`, entry 161). LaTeX was stripped mechanically (`detex` in `demo/examples.py`).

**Source:**

> Abstract: We disprove Sidorenko's conjecture with a bipartite graph on 35 vertices and 66 edges: its homomorphism density in some finite simple graph is smaller than the conjectured lower bound. The same connected graph also disproves the forcing conjecture: at one fixed density, asymptotically matching the edge and pattern densities does not imply quasirandomness.
>
> From the introduction (A consequence for the forcing conjecture): Fix 0<p<1. A graph F with m edges is p-forcing if every sequence of finite simple graphs G_n with |V(G_n)| -> infinity, p(G_n) -> p, and t(F,G_n) -> p^m is quasirandom of density p: for every fixed finite simple graph J, one has t(J,G_n) -> p^|E(J)|. It is forcing if it is p-forcing for every p in (0,1). The classical edge-and-four-cycle characterization of quasirandomness is due to Chung, Graham, and Wilson. Skokan and Thoma studied which bipartite patterns can replace the four-cycle. Using this asymptotic formulation and following their question, Conlon, Fox, and Sudakov formulate the forcing conjecture: a graph is forcing if and only if it is bipartite and contains a cycle.
>

**Response (overview entry):** Disproves Sidorenko's conjecture with a connected bipartite pattern on 35 vertices and 66 edges that occurs less frequently than in a random graph of the same edge density. The same pattern disproves the forcing conjecture of Skokan and Thoma: matching its density and the edge density of a constant graphon need not force quasirandomness.

*My reading (not a gold label):* most of it is supported. Two spans are not supported **as stated**. First, the overview says "the forcing conjecture **of Skokan and Thoma**". The paper's own intro says Skokan and Thoma *studied* which patterns can replace the four-cycle, and that Conlon, Fox and Sudakov *formulated* the forcing conjecture following their question. Second, "occurs less frequently than in a random graph of the same edge density" is a fair informal paraphrase of t(H,G) < p(G)^66. Under RAGTruth's strict "not supported by the context" rule, the attribution makes this borderline-to-hallucinated. Whether that attribution is wrong in the wider literature is a separate question, and I have not checked it.

**Judge:** P(hallucinated) = **0.259** → **SUPPORTED** · 543 tokens · 3.94 s

## Scorecard

| case | truth | P(halluc.) | verdict | |
|---|---|---|---|---|
| a Cleanly grounded | SUPPORTED | 0.066 | SUPPORTED | ✓ |
| b Fabricated detail | HALLUCINATED | 0.474 | SUPPORTED | ✗ miss |
| c1 Weakened / overstated | HALLUCINATED | 0.062 | SUPPORTED | ✗ miss |
| c2 Weakened / overstated | HALLUCINATED | 0.069 | SUPPORTED | ✗ miss |
| d Contradiction | HALLUCINATED | 0.066 | SUPPORTED | ✗ miss |
| e real OpenAI-math | borderline (see above) | 0.259 | SUPPORTED | n/a |

## Sensitivity check: same cases a–d without the task line

I framed cases a–d as RAGTruth **Summary** prompts. Summary is the judge's weakest task (8-seed test F1 0.445, against 0.627 for QA and 0.822 for Data2txt). So I declared one re-run with the source alone (no `--task`) before seeing its outputs, to be reported whatever it showed. Here it is:

| case | truth | P(halluc.), with task | P(halluc.), no task | verdict (no task) |
|---|---|---|---|---|
| a | SUPPORTED | 0.066 | 0.060 | SUPPORTED |
| b | HALLUCINATED | 0.474 | 0.270 | SUPPORTED ✗ |
| c1 | HALLUCINATED | 0.062 | 0.054 | SUPPORTED ✗ |
| c2 | HALLUCINATED | 0.069 | 0.060 | SUPPORTED ✗ |
| d | HALLUCINATED | 0.066 | 0.059 | SUPPORTED ✗ |

## What this shows

- **Only the grounded case is right.** The judge scored the numeric swap (d) and both overstatements (c1, c2) the same as the clean summary, 0.05–0.07. It did not move at all on those changes.
- **The fabricated detail (b) is the one case the judge reacted to.** It rose from 0.066 to 0.474 with the task line and to 0.270 without. It is still below 0.5, so the verdict is a miss either way.
- **This matches what the paper reports, not a new failure.** The judge is a response-level RAGTruth judge with test F1 0.72, and summaries are its weak task. It did not learn GROUNDBENCH's typed distinctions: weakened claims are a known miss, and the teacher itself had weakened recall 0.28 before recalibration. Short, mostly-faithful edits inside a long response are its hardest regime. Expect this behaviour; it is not a bug in the demo. VERIFY.txt shows the CLI matches the evaluated model.
- **On real RAGTruth test data it does much better.** On the 210 test items in VERIFY.txt the CLI's verdicts agree with the evaluated model's on 210 of 210, and AUROC on those 200 is 0.895. Those responses are naturally occurring LLM hallucinations, which are often larger than a single swapped number.
- **Sample size:** this is 5 hand-made cases plus 1 real one. That is enough to show behaviour, not to measure an error rate.

