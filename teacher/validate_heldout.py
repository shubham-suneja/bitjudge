"""One-shot A' validation on GROUNDBENCH heldout_test (PHASE3_PREREG.md §1). Applies the FROZEN recal
(teacher/recal_27b.json) to Clef-27B heldout outputs and evaluates the four pre-registered STOP conditions.
Usage: python3 teacher/validate_heldout.py kaggle/out_heldout/clef27_heldout_test.jsonl
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import evaluate as E  # noqa: E402
from teacher.freeze_recal import apply  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main(path):
    recal = json.load(open(ROOT / "teacher/recal_27b.json"))
    th = np.array(recal["theta"])
    rows, _ = E.load(path)
    assert len(rows) == 219 and all(r["split"] == "heldout_test" for r in rows)
    P, y = E.arrays(rows)
    Q = apply(P, th)
    raw, cal = E.core(P, y), E.core(Q, y)
    fr, fc = E.prf(P, y), E.prf(Q, y)
    # bootstrap CI for recalibrated metrics (recal params held fixed)
    rng = np.random.default_rng(E.SEED)
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["excerpt_source_id"], []).append(i)
    keys = sorted(groups)
    boots = [E.core(Q[idx], y[idx]) for idx in
             (np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))]) for _ in range(E.N_BOOT))]
    ci = {k: [round(float(np.percentile([b[k] for b in boots], q)), 4) for q in (2.5, 97.5)]
          for k in ("accuracy", "macro_f1", "ece", "brier")}
    real = np.array([r["subset"] == "real" for r in rows])
    real_raw_correct = int((P[real].argmax(1) == y[real]).sum())
    real_cal_correct = int((Q[real].argmax(1) == y[real]).sum())
    # 80%-grounded reweighting (reported, not gated)
    w = (np.array([0.80, 0.10, 0.05, 0.05]) / (np.bincount(y, minlength=4) / len(y)))[y]
    flag = Q.argmax(1) != 0
    prior = {"flag_precision": float(np.sum(w * (flag & (y != 0))) / np.sum(w * flag)),
             "flag_recall": float(np.sum(w * (flag & (y != 0))) / np.sum(w * (y != 0))),
             "false_flag_rate_on_grounded": float(np.mean(flag[y == 0]))}
    stop = {"a_accuracy_lt_0.786": cal["accuracy"] < 0.786,
            "b_weakened_recall_lt_0.60": fc["weakened"]["recall"] < 0.60,
            "c_ece_gt_0.12": cal["ece"] > 0.12,
            "d_real_recal_loses_ge3_vs_raw": real_raw_correct - real_cal_correct >= 3}
    rep = {"n": len(rows), "raw": {**raw, "per_class": fr}, "recalibrated": {**cal, "per_class": fc, "ci95": ci,
           "confusion": E.confusion(Q, y), "reliability": E.ece(Q, y)[1]},
           "by_transform_recal": E.breakdown([{**r, "P": q} for r, q in zip(rows, Q)],
                                             lambda r: f"{r['label']}/{r['transform']}"),
           "real_23": {"n": int(real.sum()), "raw_correct": real_raw_correct, "recal_correct": real_cal_correct,
                       "cases": [(r.get("real_id"), r["label"], E.LABELS[int(p.argmax())], E.LABELS[int(q.argmax())],
                                  round(float(q.max()), 2), r["claim"][:90])
                                 for r, p, q in zip(rows, P, Q) if r["subset"] == "real"]},
           "prior_80pct_grounded": prior, "STOP": stop, "STOP_ANY": any(stop.values())}
    (ROOT / "results/heldout_validation_27b.json").write_text(json.dumps(rep, indent=1, default=float))
    print(f"raw   acc={raw['accuracy']:.3f} mF1={raw['macro_f1']:.3f} ECE={raw['ece']:.3f} weakR={fr['weakened']['recall']:.3f}")
    print(f"recal acc={cal['accuracy']:.3f} mF1={cal['macro_f1']:.3f} ECE={cal['ece']:.3f} Brier={cal['brier']:.3f} "
          f"weakR={fc['weakened']['recall']:.3f}  CI95 {ci}")
    print(f"real-23: raw {real_raw_correct}/23 -> recal {real_cal_correct}/23 | prior-80%: {prior}")
    print("STOP conditions:", stop, "-> STOP" if rep["STOP_ANY"] else "-> PROCEED")


if __name__ == "__main__":
    main(sys.argv[1])
