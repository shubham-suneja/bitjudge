"""POST-HOC (not pre-registered): 2-fold source-grouped cross-fitted recalibration (T + class offsets)
within distill_dev, for Clef-27B (probe B) and Clef-flash on the same 193 cases. heldout_test untouched."""
import json
import numpy as np
from scipy.optimize import minimize
import evaluate as E
from teacher.freeze_recal import apply as app


def crossfit(path, seed=0):
    rows, _ = E.load(path)
    P, y = E.arrays(rows)
    src = sorted({r["excerpt_source_id"] for r in rows})
    rng = np.random.default_rng(E.SEED + seed)
    fold_of = dict(zip(src, rng.permutation(len(src)) % 2))
    f = np.array([fold_of[r["excerpt_source_id"]] for r in rows])
    Q = np.zeros_like(P)
    for k in (0, 1):
        th = minimize(lambda t: E.nll(app(P[f != k], t), y[f != k]), np.zeros(4), method="Nelder-Mead",
                      options={"maxiter": 4000}).x
        Q[f == k] = app(P[f == k], th)
    return E.core(Q, y), E.prf(Q, y)["weakened"]["recall"]


out = {}
for name, path in [("clef27", "kaggle/out_v2/clef27_distill_dev.jsonl"), ("flash", "results/_flash_same_cases.jsonl")]:
    runs = [crossfit(path, s) for s in range(5)]  # 5 random source-fold assignments
    out[name] = {m: float(np.mean([r[0][m] for r in runs])) for m in ("accuracy", "macro_f1", "ece", "brier")}
    out[name]["weakened_recall"] = float(np.mean([r[1] for r in runs]))
    print(name, {k: round(v, 3) for k, v in out[name].items()})
json.dump(out, open("results/probe_b_posthoc_crossfit.json", "w"), indent=1)
