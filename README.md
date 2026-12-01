# On the Cost and Calibration of Small Grounding Judges: code, data and results

This repository accompanies the paper *On the Cost and Calibration of Small Grounding Judges* (Shubham Suneja, 2026).
The paper is in `paper/main.pdf`. Release location: https://github.com/shubham-suneja/bitjudge

It contains the study's code, its pre-registration hash chain, the students' per-seed predictions, every results file,
the baseline study, and the GROUNDBENCH benchmark. The layout is the study's own working layout, so the paths in the
hash chain and in the paper resolve from the repository root.

## Verify

```
python3 verify_release.py
```

This checks every file against `MANIFEST.sha256` and every path named in the hash chain `groundbench/PREREG.sha256`
against the last hash recorded for it there (earlier entries for the same path are disclosed amendments). Paths that
are hashed but not redistributed are listed as `not shipped` (see below).

## What is here

| path | contents |
|---|---|
| `paper/` | paper source and PDF; `compute_paper_stats.py` (baseline study and round-4 macros), `tools/compute_aux_macros.py` (all other numbers), `tools/export_aux_results.py`, `tools/count_teacher_params.py`, `figures/make_figures.py`, `tools/build_release.py` (builds this repository) |
| `results/` | every results file the paper reads (`*.json`), plus `replay_logs/` (raw output of the replay-fidelity re-run) |
| `vast/runs/` | round-3 and round-4 runs: per-seed predictions (`out/<arm>/seed<k>/student_*.jsonl`), training histories (`train_seed*.json`), selection files |
| `kaggle/` | round-1 and round-2 notebooks and their outputs (per-seed predictions, teacher labels), dataset builders and small dataset metadata |
| `student/`, `teacher/`, `teacher_pool/`, `ragtruth/`, top-level `eval_*.py`, `evaluate.py`, `run_clef.py`, `posthoc_*.py` | student training and evaluation, teacher recalibration and selection, RAGTruth scoring |
| `baselines/` | the baseline study: protocol (`PROTOCOL.md`), subset and Platt slice, runner, runs with per-model predictions, analysis (`analyze.py`, pre-registered; `ablation_pairs.py`, exploratory), report |
| `groundbench/` | GROUNDBENCH v1 (`groundbench.jsonl`, 412 cases), its builders, specs, blind audit, `PREREG.sha256`, `ATTRIBUTION.md`, `RELEASE_NOTES.md` |
| `latency/` | CPU latency scripts, `LATENCY.md`, the llama.cpp patch, and the llama-bench result tables |
| `demo/` | command-line judge and its checks |
| `*.md` at the top level | pre-registrations, briefs and result write-ups for each round (Appendix B of the paper gives the chronology) |

## GROUNDBENCH: one redaction

Six development-split cases quote two full-text passages of PuDGhost (arXiv:2606.19119), which is under arXiv's
non-exclusive licence. In `groundbench/groundbench.jsonl` their `excerpt` holds a placeholder. To rebuild the
pre-registered file:

```
python3 groundbench/restore_pudghost.py
```

It downloads the paper's v1 PDF from arXiv, extracts the passages with `pdftotext` (poppler) exactly as
`groundbench/real_seed.py` did, checks each passage's SHA-256, and checks the rebuilt file against the SHA-256
pre-registered on 2026-10-03 (`PREREG.sha256`, line 6). No held-out case is affected, so every held-out result can be
reproduced from the file as shipped. Per-source attribution is in `groundbench/ATTRIBUTION.md`.

## Re-running the numbers

- `python3 paper/tools/compute_aux_macros.py` regenerates `paper/aux_macros.tex` and `paper/appendix_perseed.tex`
  from `results/` alone.
- `python3 paper/compute_paper_stats.py` and `python3 paper/compute_paper_stats.py baselines` regenerate
  `results/paper_stats.json` and the baseline-study macros. They also need RAGTruth in `ragtruth/raw/`
  (`response.jsonl` and `source_info.jsonl` from https://github.com/ParticleMedia/RAGTruth, commit `c103204`), and,
  for the parameter counts and on-disk sizes only, the model files it names (the BitNet bf16 weights from Hugging
  Face, the GGUF files and the round-4 checkpoints), which are not shipped.
- `paper/`: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.

The paper's Reproducibility paragraph lists the few numbers that are quoted from write-ups rather than typeset from
results files.

## Not redistributed

| what | why | how to rebuild |
|---|---|---|
| training sets (`kaggle/dataset/`, `kaggle/*_dataset/st_*`, `kaggle/student_dataset/`) | RAGTruth text plus teacher targets, and they also contain the PuDGhost passages | `student/build_*_data.py`; round-3 and round-4 sets are hashed in `PREREG.sha256` |
| model checkpoints and weights | size | retrain with `student/r4_run.py` (seeds and stopping rule in `ROUND4_BRIEF.md`) |
| RAGTruth (`ragtruth/raw/`, `ragtruth/corpus/`) | public; fetch it yourself | RAGTruth repository, commit `c103204`; `ragtruth/build_corpus.py` |
| arXiv pages and full texts (`groundbench/sources/raw/`), OAI-PMH harvest (`teacher_pool/raw/`) | not covered by arXiv's CC0 metadata licence | `groundbench/fetch_sources.py`, `teacher_pool/fetch_pool.py` |
| llama.cpp and bitnet.cpp checkouts | third-party | commits in `results/latency_native.json`; patch in `latency/llama.cpp-local-patch.diff` |
| operational logs, notes and superseded drafts | machine and account details; superseded | (their hashes, where recorded, stay in the chain) |

## Licences

- Code: MIT (`LICENSE`).
- GROUNDBENCH, predictions and results files: CC BY 4.0 (`LICENSE-DATA.md`).
- Third-party material keeps its own licence: arXiv abstracts (CC0 1.0 metadata), PULSAR passages (CC BY 4.0),
  RAGTruth-derived prompts and responses in `baselines/` (RAGTruth's MIT licence; the underlying MS MARCO, Yelp
  and CNN/DM contexts keep their own terms), and Clef's `joint_schema_model.py` (Apache-2.0, licence file alongside).

## Citation

```
@misc{suneja2026grounding,
  title  = {On the Cost and Calibration of Small Grounding Judges},
  author = {Suneja, Shubham},
  year   = {2026}
}
```

AI systems (Claude, Anthropic), working under the author's direction, wrote this code, ran the experiments and drafted
the paper; see the paper's AI-assistance disclosure.
