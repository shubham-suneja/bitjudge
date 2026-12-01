# bitjudge demo: run the ternary judge on CPU

`judge_cli.py` runs the round-4 ternary grounding judge from the paper. It is the evaluated checkpoint, not a retrained or reconstructed copy (see "Is this the evaluated model?" below).

## Quick start

```bash
cd /root/.openclaw/workspace/bitjudge/demo
PY=/opt/clef-venv/bin/python          # torch 2.14.1+cpu, transformers 5.18.0 (same transformers version as the eval)

# text or file paths, either works for both arguments
$PY judge_cli.py --source "The Eiffel Tower is 330 m tall and opened in 1889." \
                 --response "The Eiffel Tower, opened in 1889, is 330 m tall."

# optional RAGTruth-style task line placed before the source
$PY judge_cli.py --task "Summarize the following news within 70 words:" --source article.txt --response summary.txt

# response (or source) from stdin
cat summary.txt | $PY judge_cli.py --source article.txt --response -

# machine-readable output
$PY judge_cli.py --source a.txt --response b.txt --json

# batch: JSONL rows {"source","response"[,"task"][,"id"]}, or raw Clef requests {"request":{...}[,"pair_id"]}
$PY judge_cli.py --batch pairs.jsonl --out preds.jsonl      # or: cat pairs.jsonl | $PY judge_cli.py --batch -
```

Output:

```
P(hallucinated) = 0.1238
verdict         = SUPPORTED  (threshold 0.5)
latency         = 3.36 s  (235 tokens, excludes 9s model load)
```

Batch rows come back as `{"id", "p_hallucinated", "verdict", "threshold", "tokens", "latency_s"}`, with per-item progress on stderr.

## What the judge is

- **A binary, response-level hallucination judge in the RAGTruth style.** It answers one question: *does the response contain content not supported by the context?* `P(hallucinated)` is its probability for "yes". The verdict is `HALLUCINATED` when P ≥ 0.5, which is the paper's operating point (`ragtruth/score_rt.py`). The same request format as RAGTruth eval is built by `ragtruth/di_adapter.py`.
- **Calibrated as it comes.** No recalibration is applied. For this seed on RAGTruth test: F1 0.724, AUROC 0.864, **ECE 0.033**. That ECE is the highest of the 8 seeds (8-seed mean 0.024, range 0.013–0.033). I picked seed 6 for ranking, not calibration (below).
- **The model:** BitNet b1.58 2B4T (packed ternary weights, fp32 activations, layers 1–15), then LoRA r16 on layers 16–17, then a Clef-style joint head (112M fp32 parameters). It was distilled by KL from recalibrated Clef-27B. The checkpoint is `vast/runs/r4_20261009T141341Z_real_s6-7/out/bitnet/best_seed6.pt` (epoch 9, val KL 0.2124, sha256 `d2f96194…`).
- **Why seed 6:** it has the highest held-out gate AUROC of the 8 round-4 ternary seeds (0.8576, `results/round4_gate.json`). Within the seed, the checkpoint follows the paper's rule: best validation KL. Note that the paper reports **8-seed means**, not a best seed. This is the best single seed on the gate set, chosen without looking at test.

## What the judge is not

- **Not a typed 4-way Clef verdict** (grounded / weakened / unsupported / contradicted). That didn't transfer; the student only learned the RAGTruth binary question.
- **Not good at subtle, local edits.** Weakened or overstated claims, a single swapped number, and one invented detail inside an otherwise faithful response mostly score like clean text. On the hand-made cases in `EXAMPLES.md`, it missed **4 of 4**. Treat it as a screen for responses that drift substantially from the source, not a fact-by-fact checker.
- **Weak on summaries.** Its 8-seed test F1 is 0.445 on Summary, against 0.627 on QA and 0.822 on Data2txt.
- **Not checked for non-English text, code, or math-heavy sources**, beyond the one real case in EXAMPLES.md.

## Latency and memory on this box (Ryzen 5 3600, 12 threads, 64 GB)

Measured on the 200-item batch run (`ext_latency.json`), PyTorch path, one pair at a time:

| | |
|---|---|
| model load | ~9 s (17 s wall-clock for a one-off call including imports) |
| per judgment, median (median 906 tokens) | 6.5 s |
| per judgment @ ~1,024 tokens | **7.2–7.3 s** (linear fit 7.29 s; 55 items at 900–1,150 tokens, median 7.24 s) |
| @ 2,048 tokens | ~14.8 s (fit; longest item seen 2,036 tok → 14.4 s) |
| peak RAM | 11.5 GB |
| inputs | truncated at 4,096 tokens (as in training/eval) |

**How this compares with the paper's ~6.3 s per 1,024-token judgment.** The paper's number is bitnet.cpp/llama.cpp prefill of the full 30-layer body (6.15 / 6.46 s) plus the 0.11 s head, using native ternary kernels. This CLI deliberately does not use those kernels. It runs the same PyTorch code the model was evaluated with, which unpacks the ternary weights to fp32 on every forward (transformers warns about this) but runs only 17 layers. That is how the CLI can be the evaluated model, and it costs about 1 s per judgment. Porting the bottom 15 layers to bitnet.cpp would cut latency, but it would need its own fidelity check against these outputs.

## Is this the evaluated model? (`VERIFY.txt`, `DIAGNOSE.txt`)

The short answer: **yes, to within about 0.01 in probability, not bit-exactly.**

- The gate I declared beforehand required |p_cli − p_recorded| ≤ 1e-3 on 10 RAGTruth-test items. It **failed**: max 0.030, though all 10 verdicts matched. I left it as a failure.
- Extension, 200 more test items through `--batch`:
  - **Verdicts:** 0/200 flip.
  - **Probability gap:** median 0.005, p95 0.032, max 0.092.
  - **Ranking quality:** AUROC 0.8947 vs 0.8946 recorded; F1 identical.
  - **Identity:** the CLI is closest to recorded seed 6 by about 6× (mean gap 0.0095, vs 0.057–0.078 for each other seed).
- Diagnosis: CPU inference is bit-deterministic. Thread count makes no difference, and replaying the eval's batch pairing changes ≤ 3e-4. The residual is GPU-vs-CPU arithmetic, passed through BitNet's per-token int8 activation rounding and the fp8 residual rounding the eval cache used. The CLI reproduces that fp8 round trip; `--no-fp8` switches it off, which shifts outputs by ≤ 0.008.

> **Correction (2026-10-16).** The diagnosis above, that the drift comes from GPU vs CPU arithmetic, turned out to be **wrong**.
> - **What showed it.** The baseline study re-ran seed 6 on an RTX 4090 with the eval's own software stack. It drifted from the stored predictions by the same amount: median 0.0056, max 0.117, 8 of 750 verdicts flipped.
> - **What that means.** The drift appears whenever the model is re-run, on any hardware.
> - **Likely cause (not isolated).** The eval ran items in padded micro-batches of 2, which changes kernel shapes. BitNet's int8 activation rounding and the fp8 cache rounding then amplify tiny differences.
> - **What is unchanged.** The CLI is the evaluated checkpoint, closest to seed 6 by about 6×.
> - **Verdict agreement.** It is about 99% of items, not 100%: the GPU re-run flipped 8 of 750.
> - **Aggregate metrics hold.** On the 750-item subset, the GPU re-run gives AUROC 0.860 vs 0.861 stored, and F1 0.714 vs 0.718.

## Files

- `judge_cli.py`: the CLI. It imports the round-4 code unchanged (`student/r3_student.py`, `kaggle/r4_dataset/joint_schema_model.py`, `ragtruth/di_adapter.py`).
- `verify.py` → `VERIFY.txt`: the sanity gate. `verify_extended.py` → appends the 200-item check and writes `ext_latency.json`.
- `diagnose.py` → `DIAGNOSE.txt`: where the CPU/GPU drift comes from.
- `examples.py` → `EXAMPLES.md`: showcase cases with outputs exactly as produced.
