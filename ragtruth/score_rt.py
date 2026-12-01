"""RAGTruth scoring, Decision Index 0.2.1 benchmark 59 rule (research/RAGTRUTH_PROTOCOL.md) + calibration metrics.

Predict hallucinated iff P(true) >= 0.5; headline = F1 on the hallucinated class pooled over all rows.
Also: accuracy, balanced accuracy, AUROC, binary ECE (15 bins on max(p,1-p)), Brier, per task, cluster-bootstrap CI
over source documents. Usage as a library (score(...)) or CLI: python3 ragtruth/score_rt.py <outputs.jsonl> [platt.json]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED, N_BOOT, N_BINS = 20261003, 2000, 15


_GOLD = None


def gold():
    global _GOLD
    if _GOLD is not None:
        return _GOLD
    R = {json.loads(l)["id"]: json.loads(l) for l in (HERE / "raw/response.jsonl").open()}
    S = {json.loads(l)["source_id"]: json.loads(l) for l in (HERE / "raw/source_info.jsonl").open()}
    _GOLD = {f"rt-test-{i}": {"y": int(bool(r["labels"])), "task": S[r["source_id"]]["task_type"],
                              "source": r["source_id"]} for i, r in R.items() if r["split"] == "test"}
    return _GOLD


def platt(p, prm):
    z = np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1))
    return 1 / (1 + np.exp(-(prm["a"] * z + prm["b"])))


def metrics(p, y):
    pred = (p >= 0.5).astype(int)
    tp, fp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    tnr = float(((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1))
    conf = np.maximum(p, 1 - p)
    correct = (pred == y)
    bins = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
    ece = sum((bins == b).mean() * abs(correct[bins == b].mean() - conf[bins == b].mean())
              for b in range(N_BINS) if (bins == b).any())
    from scipy.stats import rankdata
    ranks = rankdata(p)  # average ranks for ties (a constant predictor must give AUROC 0.5)
    n1, n0 = y.sum(), (1 - y).sum()
    auroc = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)) if n1 and n0 else float("nan")
    return {"n": int(len(y)), "f1_hallucinated": float(f1), "precision": float(prec), "recall": float(rec),
            "accuracy": float(correct.mean()), "balanced_accuracy": float((rec + tnr) / 2), "auroc": auroc,
            "ece": float(ece), "brier": float(((p - y) ** 2).mean()), "mean_p": float(p.mean()),
            "pred_pos_rate": float(pred.mean())}


def score(rows, prm=None, qid="q"):
    """rows: iterable of {"pair_id", "probs": {qid: {"true": p}}}. Returns overall + per-task + CI."""
    G = gold()
    rows = [r for r in rows if r["pair_id"] in G]
    p = np.array([r["probs"][qid]["true"] for r in rows], dtype=float)
    if prm:
        p = platt(p, prm)
    y = np.array([G[r["pair_id"]]["y"] for r in rows])
    task = np.array([G[r["pair_id"]]["task"] for r in rows])
    src = np.array([G[r["pair_id"]]["source"] for r in rows])
    out = {"overall": metrics(p, y), "missing": len(G) - len(rows)}
    out["per_task"] = {t: metrics(p[task == t], y[task == t]) for t in sorted(set(task))}
    groups = defaultdict(list)
    for i, s in enumerate(src):
        groups[s].append(i)
    keys = sorted(groups)
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        bs.append(metrics(p[idx], y[idx]))
    out["ci95"] = {k: [round(float(np.percentile([b[k] for b in bs], q)), 4) for q in (2.5, 97.5)]
                   for k in ("f1_hallucinated", "balanced_accuracy", "auroc", "ece", "brier")}
    out["_p"], out["_y"], out["_src"] = p.tolist(), y.tolist(), src.tolist()  # for paired comparisons
    return out


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]
    prm = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
    r = score(rows, prm)
    o = r["overall"]
    print(f"n={o['n']} (missing {r['missing']})  F1_halluc={o['f1_hallucinated']:.4f} P={o['precision']:.3f} "
          f"R={o['recall']:.3f} acc={o['accuracy']:.3f} BAcc={o['balanced_accuracy']:.3f} AUROC={o['auroc']:.3f} "
          f"ECE={o['ece']:.3f} Brier={o['brier']:.3f}")
    print("CI95", r["ci95"])
    for t, m in r["per_task"].items():
        print(f"  {t:9s} n={m['n']} F1={m['f1_hallucinated']:.3f} BAcc={m['balanced_accuracy']:.3f} ECE={m['ece']:.3f}")
