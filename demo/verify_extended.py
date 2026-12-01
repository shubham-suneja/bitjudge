#!/usr/bin/env python3
"""Extension of the sanity gate (post hoc, after the 10-item check FAILED its declared 1e-3 tolerance):
200 more seeded RAGTruth-test items run through `judge_cli.py --batch` (exact eval requests), compared with the
recorded seed-6 predictions and with every other recorded seed. Appends to demo/VERIFY.txt; writes ext_latency.json."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "ragtruth"))
sys.path.insert(0, str(ROOT))
import score_rt as RT  # noqa: E402
from eval_round4 import auroc  # noqa: E402

pred = [json.loads(l) for l in open(sys.argv[1])]
REC = {}
for f in sorted((ROOT / "vast/runs").glob("r4_*_real_s*/out/bitnet/seed*/student_rt.jsonl")):
    REC[int(f.parent.name[4:])] = {json.loads(l)["pair_id"]: json.loads(l)["probs"]["q"]["true"] for l in open(f)}
G = RT.gold()
ids = [r["id"] for r in pred]
p = np.array([r["p_hallucinated"] for r in pred])
r6 = np.array([REC[6][i] for i in ids])
y = np.array([G[i]["y"] for i in ids])
d = np.abs(p - r6)
flip = ((p >= .5) != (r6 >= .5))
L = []
w = L.append
w("")
w("=" * 100)
w("EXTENSION (post hoc; added after the 10-item gate above failed its declared tolerance)")
w(f"{len(ids)} more RAGTruth-test items (seed 20261015, disjoint from the 10 above), run end-to-end through "
  "`judge_cli.py --batch` with the exact eval requests.")
w(f"|p_cli - p_recorded(seed 6)|: median {np.median(d):.4f}, mean {d.mean():.4f}, p95 {np.percentile(d, 95):.4f}, "
  f"max {d.max():.4f}; within 1e-3: {(d <= 1e-3).sum()}/{len(d)}; within 0.01: {(d <= .01).sum()}/{len(d)}")
w(f"verdict flips at 0.5: {flip.sum()}/{len(d)}" + ("" if not flip.any() else " -> " + ", ".join(
    f"{i} (rec {REC[6][i]:.3f} / cli {pp:.3f})" for i, pp, f in zip(ids, p, flip) if f)))
w(f"on these {len(ids)} items: AUROC cli {auroc(p, y):.4f} vs recorded {auroc(r6, y):.4f}; "
  f"F1 cli {RT.metrics(p, y)['f1_hallucinated']:.4f} vs recorded {RT.metrics(r6, y)['f1_hallucinated']:.4f}")
w("identity check (mean |p_cli - p_recorded(seed s)|, same items):")
for s in sorted(REC):
    w(f"  seed {s}: {np.mean([abs(a - REC[s][i]) for a, i in zip(p, ids)]):.4f}" + ("   <- the checkpoint the CLI loads" if s == 6 else ""))
with open(HERE / "VERIFY.txt", "a") as f:
    f.write("\n".join(L) + "\n")
print("\n".join(L))
json.dump([{"id": r["id"], "tokens": r["tokens"], "latency_s": r["latency_s"]} for r in pred],
          open(HERE / "ext_latency.json", "w"))
