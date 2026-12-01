#!/usr/bin/env python3
"""EXPLORATORY (not in PROTOCOL.md; added 2026-10-16 after all results were known, for the comparative reframe).
Same body, prompted vs distilled, on the same 750 subset items:
  BitNet b1.58 2B4T: prompted (bitnet-2b4t, logit)      vs ternary judge (8-seed round-4 stored predictions)
  Qwen2.5-1.5B-Instruct: prompted (qwen2.5-1.5b, logit) vs fp peer judge (8-seed round-4 stored predictions)
Same metrics, cluster bootstrap and seeds as analyze.py (B=2000, seed 20261014; two-level for 8-seed rows).
Reads prompted predictions from the baseline runs and writes results/baselines_ablation.json. Never modifies baselines_metrics.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

ROOT = A.ROOT
METRICS = json.load(open(ROOT / "results/baselines_metrics.json"))


def stored(arm):
    out = {}
    for f in sorted((ROOT / "vast/runs").glob(f"r4_*_real_s*/out/{arm}/seed*/student_rt.jsonl")):
        out[int(f.parent.name[4:])] = {r["pair_id"]: r["probs"]["q"]["true"] for r in A.jl(f)}
    assert sorted(out) == list(range(8)), arm
    return out


def prompted(key, ids):
    alt = [r / "out" / key for r in sorted((ROOT / "baselines/runs").glob("*_ours")) if (r / "out" / key / "subset.jsonl").exists()]
    d = alt[-1] if alt else Path(METRICS["run"]) / "out" / key
    S = {r["pair_id"]: r for r in A.jl(d / "subset.jsonl")}
    return np.array([[S[i]["p_logit"] for i in ids]])


def main():
    sub = A.jl(ROOT / "baselines/subset.jsonl")
    ids = [r["pair_id"] for r in sub]
    y = np.array([r["y"] for r in sub])
    groups = {}
    for k, r in enumerate(sub):
        groups.setdefault(r["source"], []).append(k)
    groups = [np.array(v) for _, v in sorted(groups.items())]
    rng = np.random.default_rng(A.SEED)
    draws = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(A.B)]
    seed_draws = [rng.integers(0, 8, 8) for _ in range(A.B)]

    def m(P, idx):
        return {k: float(np.mean([A.metrics(p[idx], y[idx])[k] for p in P])) for k in A.KEYS}

    res = {"generated_by": "baselines/ablation_pairs.py", "status": "exploratory, not pre-registered",
           "n": len(ids), "B": A.B, "seed": A.SEED, "pairs": {}}
    for body, arm, key in (("BitNet b1.58 2B4T", "bitnet", "bitnet-2b4t"), ("Qwen2.5-1.5B-Instruct", "qwen", "qwen2.5-1.5b")):
        st = stored(arm)
        D = np.array([[st[s][i] for i in ids] for s in range(8)])
        Pp = prompted(key, ids)
        full = np.arange(len(y))
        dist, prom = m(D, full), m(Pp, full)
        bs = []
        for b in range(A.B):
            md, mp = m(D[seed_draws[b]], draws[b]), m(Pp, draws[b])
            bs.append({k: (md[k], mp[k], md[k] - mp[k]) for k in A.HEAD})
        ci = lambda k, j: [float(np.percentile([x[k][j] for x in bs], q)) for q in (2.5, 97.5)]  # noqa: E731
        res["pairs"][arm] = {"body": body, "prompted_key": key,
                             "distilled": {"overall": dist, "ci95": {k: ci(k, 0) for k in A.HEAD}},
                             "prompted": {"overall": prom, "ci95": {k: ci(k, 1) for k in A.HEAD}},
                             "diff_distilled_minus_prompted": {k: {"diff": dist[k] - prom[k], "ci95": ci(k, 2)} for k in A.HEAD}}
        print(f"{body:24s} distilled AUROC {dist['auroc']:.3f} F1 {dist['f1_hallucinated']:.3f} ECE {dist['ece']:.3f} | "
              f"prompted AUROC {prom['auroc']:.3f} F1 {prom['f1_hallucinated']:.3f} | dAUROC {dist['auroc']-prom['auroc']:+.3f} {ci('auroc', 2)}")
    json.dump(res, open(ROOT / "results/baselines_ablation.json", "w"), indent=1)


if __name__ == "__main__":
    main()
