"""Freeze the binary-question (Decision Index RAGTruth q) recalibration for the 27B teacher: Platt scaling
p' = sigmoid(a*logit(p) + b), fit ONCE by NLL on the RAGTruth TRAIN 'platt' slice (300 responses, sources disjoint
from all training/val pairs and from test). Output teacher/platt_27b_ragtruth.json."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent


def main(out_path):
    R = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "ragtruth/raw/response.jsonl").open()}
    rows = [json.loads(l) for l in open(out_path)]
    assert len(rows) == 300 and all(r["pair_id"].startswith("rt-platt-") for r in rows)
    p = np.clip(np.array([r["probs"]["q"]["true"] for r in rows]), 1e-9, 1 - 1e-9)
    y = np.array([int(bool(R[r["pair_id"].split("-")[-1]]["labels"])) for r in rows])
    z = np.log(p / (1 - p))

    def nll(t):
        q = np.clip(1 / (1 + np.exp(-(t[0] * z + t[1]))), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    r = minimize(nll, np.array([1.0, 0.0]), method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-10})
    out = {"form": "p' = sigmoid(a*logit(p) + b)", "a": float(r.x[0]), "b": float(r.x[1]),
           "fit_on": "RAGTruth train 'platt' slice, 300 responses (ragtruth/corpus/platt.jsonl)",
           "nll_before": float(nll([1.0, 0.0])), "nll_after": float(r.fun), "positive_rate": float(y.mean())}
    json.dump(out, open(ROOT / "teacher/platt_27b_ragtruth.json", "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
