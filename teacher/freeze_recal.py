"""Freeze the A' teacher recalibration: Clef-27B nf4 verdict logits -> T + per-class offsets, fit ONCE by NLL on
all of GROUNDBENCH distill_dev (193). Output teacher/recal_27b.json (frozen; hashed in PREREG)."""
import json
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import evaluate as E  # noqa: E402

LABELS = E.LABELS  # grounded, weakened, unsupported, contradicted


def apply(P, theta):
    Z = np.log(np.clip(P, 1e-12, 1)) / np.exp(theta[0]) + np.r_[0.0, theta[1:]]
    Z = np.exp(Z - Z.max(1, keepdims=True))
    return Z / Z.sum(1, keepdims=True)


if __name__ == "__main__":
    from scipy.optimize import minimize
    rows, _ = E.load("kaggle/out_v2/clef27_distill_dev.jsonl")
    P, y = E.arrays(rows)
    best = None
    for x0 in ([0, 0, 0, 0], [np.log(0.3), 5, 7, 7], [np.log(0.5), 2, 3, 3]):  # multi-start Nelder-Mead
        r = minimize(lambda t: E.nll(apply(P, t), y), np.array(x0, float), method="Nelder-Mead",
                     options={"maxiter": 8000, "xatol": 1e-6, "fatol": 1e-9})
        best = r if best is None or r.fun < best.fun else best
    th = best.x
    Q = apply(P, th)
    out = {"model": "Cloudflare/clef (27B) nf4/fp16 on 2xT4, schema run_clef.py sha c6e132f0",
           "fit_on": "GROUNDBENCH distill_dev, 193 cases (kaggle/out_v2/clef27_distill_dev.jsonl)",
           "form": "p' = softmax(log(p)/T + b), labels order " + ",".join(LABELS) + ", b_grounded = 0",
           "theta": th.tolist(), "T": float(np.exp(th[0])),
           "b": dict(zip(LABELS, [0.0] + th[1:].tolist())),
           "dev_nll_before": E.nll(P, y), "dev_nll_after": float(best.fun),
           "dev_in_sample_after": E.core(Q, y)}
    json.dump(out, open("teacher/recal_27b.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("T", "b", "dev_nll_before", "dev_nll_after")}, indent=1))
