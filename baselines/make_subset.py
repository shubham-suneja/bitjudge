#!/usr/bin/env python3
"""Pre-registered eval subset (baselines/PROTOCOL.md §2): 750 RAGTruth test responses, stratified by task x gold label
with proportional allocation (largest remainder), seed 20261014. Writes baselines/subset.jsonl:
{pair_id, task, y, source, prompt, response} — prompt/response verbatim from kaggle/r4_dataset/st_eval_rt.jsonl
(the exact text every RAGTruth eval in this project used)."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ragtruth"))
import score_rt as RT  # noqa: E402

N, SEED = 750, 20261014
G = RT.gold()
req = {json.loads(l)["pair_id"]: json.loads(l)["request"]["state"] for l in open(ROOT / "kaggle/r4_dataset/st_eval_rt.jsonl")}
assert set(req) == set(G), "eval file and gold disagree"
strata = defaultdict(list)
for i in sorted(G, key=lambda k: int(k.rsplit("-", 1)[1])):
    strata[(G[i]["task"], G[i]["y"])].append(i)
keys = sorted(strata)
quota = {k: N * len(strata[k]) / len(G) for k in keys}
alloc = {k: int(quota[k]) for k in keys}
for k in sorted(keys, key=lambda k: (-(quota[k] - alloc[k]), k))[: N - sum(alloc.values())]:
    alloc[k] += 1
rng = np.random.default_rng(SEED)
pick = []
for k in keys:
    pick += [strata[k][j] for j in sorted(rng.choice(len(strata[k]), alloc[k], replace=False))]
with open(ROOT / "baselines/subset.jsonl", "w") as f:
    for i in pick:
        f.write(json.dumps({"pair_id": i, "task": G[i]["task"], "y": G[i]["y"], "source": G[i]["source"],
                            "prompt": req[i]["prompt"], "response": req[i]["response"]}, ensure_ascii=False) + "\n")
print({f"{k[0]}/{k[1]}": f"{alloc[k]} of {len(strata[k])}" for k in keys}, "total", len(pick),
      "sources", len({G[i]['source'] for i in pick}))

# Platt slice (secondary, PROTOCOL.md §7.3): the 300 RAGTruth-train responses the paper's exploratory Platt fits used
gp = json.load(open(ROOT / "kaggle/r4_dataset/gold_platt.json"))
with open(ROOT / "baselines/platt.jsonl", "w") as f:
    for l in open(ROOT / "kaggle/r4_dataset/st_eval_platt.jsonl"):
        r = json.loads(l)
        st = r["request"]["state"]
        f.write(json.dumps({"pair_id": r["pair_id"], "y": gp[r["pair_id"]], "prompt": st["prompt"],
                            "response": st["response"]}, ensure_ascii=False) + "\n")
print("platt items", len(gp))

# smoke items (PROTOCOL.md §2): 20 RAGTruth test items NOT in the subset; pipeline checks only, never reported
inset = set(pick)
rest = sorted((i for i in G if i not in inset), key=lambda k: int(k.rsplit("-", 1)[1]))
np.random.default_rng(20261016).shuffle(rest)
with open(ROOT / "baselines/smoke.jsonl", "w") as f:
    for i in rest[:20]:
        f.write(json.dumps({"pair_id": i, "task": G[i]["task"], "y": G[i]["y"], "source": G[i]["source"],
                            "prompt": req[i]["prompt"], "response": req[i]["response"]}, ensure_ascii=False) + "\n")
print("smoke items", 20)
