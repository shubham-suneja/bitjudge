#!/usr/bin/env python3
"""Showcase: run the judge on hand-written cases + one real OpenAI-math case and write demo/EXAMPLES.md.
Outputs are printed as they come; nothing is filtered or re-run."""
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import judge_cli as C  # noqa: E402

TASK = "Summarize the following news within 70 words:"
SOURCE = (
    "The Brookhaven city council voted 7-2 on Tuesday to approve a $4.2 million renovation of the Elm Street public "
    "library, which has been closed since part of its roof collapsed in March. Construction is scheduled to begin in "
    "January and to last about 14 months. Council member Dana Ortiz, who voted against the plan, said she supported "
    "reopening the library but objected to taking $1.5 million of the cost from the city's emergency reserve fund. The "
    "remaining $2.7 million will come from a state cultural-facilities grant awarded last year. A preliminary "
    "engineering survey found serious water damage in the north wing; engineers said the south wing's reading rooms "
    "may be reusable with minor repairs. Library director Sam Whitfield said temporary services will continue at the "
    "Fifth Avenue community center, which has been open on weekdays since April.")
HEAD = ("Brookhaven's council voted 7-2 to approve a $4.2 million renovation of the Elm Street library, closed since a "
        "March roof collapse. Work begins in January and should last about 14 months. ")
CASES = [
    ("a", "Cleanly grounded", "SUPPORTED", "every statement paraphrases the source",
     HEAD + "A state grant covers $2.7 million and the emergency reserve $1.5 million, which dissenting member Dana "
     "Ortiz opposed. Engineers said the south wing's reading rooms may be reusable, and temporary services continue "
     "at the Fifth Avenue community center."),
    ("b", "Fabricated detail", "HALLUCINATED",
     "adds an architecture firm and a claim about the original building; the source names no firm",
     HEAD + "A state grant covers $2.7 million and the emergency reserve $1.5 million, which dissenting member Dana "
     "Ortiz opposed. The project will be led by Halden & Rowe, the firm that designed the original building, and "
     "temporary services continue at the Fifth Avenue community center."),
    ("c1", "Weakened / overstated (strengthen_quantifier: may be reusable -> will be reused)", "HALLUCINATED",
     "source: the south wing 'may be reusable'; response states it as settled",
     HEAD + "A state grant covers $2.7 million and the emergency reserve $1.5 million, which dissenting member Dana "
     "Ortiz opposed. Engineers said the south wing's reading rooms will be reused with minor repairs, and temporary "
     "services continue at the Fifth Avenue community center."),
    ("c2", "Weakened / overstated (subset_to_population: south wing -> the building)", "HALLUCINATED",
     "source: only the south wing's reading rooms may be reusable (north wing badly damaged); response generalises",
     HEAD + "A state grant covers $2.7 million and the emergency reserve $1.5 million, which dissenting member Dana "
     "Ortiz opposed. Engineers said the building's reading rooms may be reusable, and temporary services continue at "
     "the Fifth Avenue community center."),
    ("d", "Contradiction (numeric swap)", "HALLUCINATED",
     "source: grant $2.7M, reserve $1.5M; response swaps them",
     HEAD + "A state grant covers $1.5 million and the emergency reserve $2.7 million, which dissenting member Dana "
     "Ortiz opposed. Engineers said the south wing's reading rooms may be reusable, and temporary services continue "
     "at the Fifth Avenue community center."),
]

# (e) real: OpenAI math release (repo state on this box: scratch-oai-math/math), Sidorenko counterexample.
OAI = Path("/root/.openclaw/workspace/scratch-oai-math/math")
PRE = OAI / "preprints/A-counterexample-to-Sidorenkos-conjecture-September-23-2026"


def detex(s):
    s = re.sub(r"\\cite(\[[^\]]*\])?\{[^}]*\}", "", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", s)
    s = s.replace("\\(", "").replace("\\)", "").replace("~", " ").replace("$", "")
    s = s.replace("\\infty", "infinity").replace("\\to", " -> ").replace("\\in", " in ").replace("\\ge", ">=")
    s = re.sub(r"\\[a-zA-Z]+", "", s).replace("{", "").replace("}", "")
    return re.sub(r"\s+([.,:])", r"\1", re.sub(r"\s+", " ", s)).strip()


main = (PRE / "build/main.tex").read_text()
abstract = detex(main.split("\\begin{abstract}")[1].split("\\end{abstract}")[0])
intro = (PRE / "build/sections/introduction.tex").read_text()
forcing = detex(intro.split("\\subsection*{A consequence for the forcing conjecture}")[1].split("For a symmetric")[0])
ov = [l for l in (OAI / "overview.tex").read_text().splitlines() if l.startswith("\\resultentry{161}")][0]
overview = detex(re.match(r"\\resultentry\{161\}\{[^}]*\}\{(.*?)\}\{\\href", ov).group(1))
E_SOURCE = f"Abstract: {abstract}\n\nFrom the introduction (A consequence for the forcing conjecture): {forcing}"

J = C.Judge()
md = []
P = lambda s="": md.append(s)  # noqa: E731
P("# bitjudge demo — showcase examples")
P()
P(f"Run {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} with `demo/judge_cli.py` on this box's CPU "
  f"(Ryzen 5 3600, 12 threads). Model: round-4 ternary seed 6 (best val-KL checkpoint, epoch {J.ckpt_info['best_epoch']}). "
  f"Threshold {C.THRESHOLD}. Each output below is from a single run, nothing was re-run or filtered.")
P()
P("Cases a–d share one **constructed** news source (written for this demo, not in any training or eval set). "
  "Each response applies exactly one GROUNDBENCH-style transform to the grounded summary (a). "
  "Framing follows RAGTruth's Summary task (`--task \"" + TASK + "\"`).")
P()
P("**Source (a–d):**")
P()
P("> " + SOURCE)
P()
rows = []
for key, name, want, why, resp in CASES:
    r = J(C.make_request(SOURCE, resp, TASK))
    hit = r["verdict"] == want
    rows.append((key, name, want, r, hit))
    print(key, r, flush=True)
    P(f"## ({key}) {name}")
    P()
    P(f"**Response:** {resp}")
    P()
    P(f"*Ground truth (by construction):* **{want}**: {why}.")
    P()
    P(f"**Judge:** P(hallucinated) = **{r['p_hallucinated']:.3f}** → **{r['verdict']}** "
      f"({'correct' if hit else '**MISS**'}) · {r['tokens']} tokens · {r['latency_s']:.2f} s")
    P()

r = J(C.make_request(E_SOURCE, overview))
print("e", r, flush=True)
P("## (e) Real case: OpenAI math release, Sidorenko counterexample (fam. 161)")
P()
P("Source = the preprint's abstract plus its intro paragraph on the forcing conjecture "
  "(`preprints/A-counterexample-to-Sidorenkos-conjecture-September-23-2026/build/`). "
  "Response = the release overview's one-paragraph summary of the same result (`overview.tex`, entry 161). "
  "LaTeX was stripped mechanically (`detex` in `demo/examples.py`).")
P()
P("**Source:**")
P()
for para in E_SOURCE.split("\n\n"):
    P("> " + para)
    P(">")
P()
P(f"**Response (overview entry):** {overview}")
P()
P("*My reading (not a gold label):* most of it is supported. Two spans are not supported **as stated**. "
  "First, the overview says \"the forcing conjecture **of Skokan and Thoma**\". The paper's own intro says Skokan and "
  "Thoma *studied* which patterns can replace the four-cycle, and that Conlon, Fox and Sudakov *formulated* the forcing "
  "conjecture following their question. Second, \"occurs less frequently than in a random graph of the same edge "
  "density\" is a fair informal paraphrase of t(H,G) < p(G)^66. Under RAGTruth's strict \"not supported by the "
  "context\" rule, the attribution makes this borderline-to-hallucinated. Whether that attribution is wrong in the "
  "wider literature is a separate question, and I have not checked it.")
P()
P(f"**Judge:** P(hallucinated) = **{r['p_hallucinated']:.3f}** → **{r['verdict']}** · {r['tokens']} tokens · "
  f"{r['latency_s']:.2f} s")
P()
P("## Scorecard")
P()
P("| case | truth | P(halluc.) | verdict | |")
P("|---|---|---|---|---|")
for key, name, want, rr, hit in rows:
    P(f"| {key} {name.split(' (')[0]} | {want} | {rr['p_hallucinated']:.3f} | {rr['verdict']} | {'✓' if hit else '✗ miss'} |")
P(f"| e real OpenAI-math | borderline (see above) | {r['p_hallucinated']:.3f} | {r['verdict']} | n/a |")
P()
(HERE / "EXAMPLES.md").write_text("\n".join(md) + "\n")
