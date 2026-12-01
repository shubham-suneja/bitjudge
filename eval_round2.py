"""Round-2 evaluation (FOLLOWUP_BRIEF.md §4–5), applied mechanically.

Usage: python3 eval_round2.py <ternary_out_dir> <control_out_dir>   (each = fetched /kaggle/working/r2)
Gate (per arm): gate.json AUROC on RAGTruth val >= 0.85 (computed in-kernel BEFORE test prediction; re-verified here).
Q2 estimand: dECE = ECE(ternary student) - ECE(fp student) on RAGTruth test, paired cluster bootstrap over source docs;
non-inferiority margin 0.02: CI upper <= +0.02 -> survives; CI lower > 0 -> degrades; else inconclusive.
Interpreted ONLY if both arms PASS the gate (brief §4 table). Exploratory: per-student Platt (fit on the platt slice,
gold) -> test ECE; GROUNDBENCH heldout (secondary).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ragtruth"))
import evaluate as E  # noqa: E402
import score_rt as RT  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

MARGIN, SEED, N_BOOT = 0.02, 20261003, 2000
L = E.LABELS


def load(p):
    return {json.loads(l)["pair_id"]: json.loads(l) for l in open(p)}


def auroc(s, y):
    r = rankdata(s)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_platt(p, y):
    z = np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1))
    f = lambda t: -np.mean(y * np.log(np.clip(1 / (1 + np.exp(-(t[0] * z + t[1]))), 1e-12, 1)) +
                           (1 - y) * np.log(np.clip(1 - 1 / (1 + np.exp(-(t[0] * z + t[1]))), 1e-12, 1)))
    t = minimize(f, np.array([1.0, 0.0]), method="Nelder-Mead").x
    return {"a": float(t[0]), "b": float(t[1])}


def arm_block(d, name):
    d = Path(d)
    gate = json.load(open(d / "gate.json"))
    G = RT.gold()
    ids = sorted(G)
    st = load(d / "student_rt.jsonl")
    p = np.array([st[i]["probs"]["q"]["true"] for i in ids])
    y = np.array([G[i]["y"] for i in ids])
    # re-verify gate from saved val predictions
    gv = json.load(open(ROOT / "kaggle/r2_dataset/gold_rt_val.json"))
    sv = [r for r in map(json.loads, open(d / "student_val.jsonl")) if r["pair_id"] in gv]
    gate_re = auroc(np.array([r["probs"]["q"]["true"] for r in sv]), np.array([gv[r["pair_id"]] for r in sv]))
    # exploratory Platt on the platt slice (train split, gold)
    gp = json.load(open(ROOT / "kaggle/r2_dataset/gold_platt.json"))
    spl = [r for r in map(json.loads, open(d / "student_platt.jsonl")) if r["pair_id"] in gp]
    prm = fit_platt(np.array([r["probs"]["q"]["true"] for r in spl]), np.array([gp[r["pair_id"]] for r in spl]))
    out = {"arm": name, "gate": gate, "gate_reverified_auroc": gate_re, "selection": json.load(open(d / "selection.json")),
           "rt_test": RT.metrics(p, y), "rt_test_platt_exploratory": {**RT.metrics(RT.platt(p, prm), y), "platt": prm},
           "rt_per_task": {t: RT.metrics(p[np.array([G[i]["task"] for i in ids]) == t],
                                         y[np.array([G[i]["task"] for i in ids]) == t]) for t in ("QA", "Summary", "Data2txt")}}
    # GROUNDBENCH heldout (secondary)
    bench = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "groundbench/groundbench.jsonl").open()}
    sg = load(d / "student_gb.jsonl")
    hid = sorted(i for i, c in bench.items() if c["split"] == "heldout_test")
    P = np.array([[sg[i]["probs"]["verdict"][k] for k in L] for i in hid])
    yy = np.array([L.index(bench[i]["label"]) for i in hid])
    out["gb_heldout"] = {**E.core(P, yy), "weakened_recall": E.prf(P, yy)["weakened"]["recall"]}
    return out, p, y, ids, G


def main(tdir, cdir, out_path=None):
    tern, pt_, y, ids, G = arm_block(tdir, "ternary")
    ctrl, pc_, y2, _, _ = arm_block(cdir, "control")
    assert (y == y2).all()
    groups = {}
    for k, i in enumerate(ids):
        groups.setdefault(G[i]["source"], []).append(k)
    keys = sorted(groups)
    rng = np.random.default_rng(SEED)

    def d(idx):
        a, b = RT.metrics(pt_[idx], y[idx]), RT.metrics(pc_[idx], y[idx])
        return {k: a[k] - b[k] for k in ("ece", "brier", "auroc", "f1_hallucinated")}
    point = d(np.arange(len(y)))
    boots = [d(np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))])) for _ in range(N_BOOT)]
    ci = {k: [float(np.percentile([b[k] for b in boots], q)) for q in (2.5, 97.5)] for k in point}
    passT, passC = tern["gate"]["PASS"], ctrl["gate"]["PASS"]
    if passT and passC:
        lo, hi = ci["ece"]
        verdict = ("calibration SURVIVES ternarisation (non-inferior, margin 0.02)" if hi <= MARGIN else
                   "calibration DEGRADES under ternarisation" if lo > 0 else "INCONCLUSIVE")
    elif passC and not passT:
        verdict = "CAPABILITY result: ternary body fails the gate where the fp control passes; Q2 not answered"
    elif passT and not passC:
        verdict = "ANOMALY: ternary passes, control fails; Q2 not answered"
    else:
        verdict = "NEGATIVE: both fail the gate (frozen-feature distillation insufficient); Q2 not answered"
    rep = {"ternary": tern, "control": ctrl, "dECE_tern_minus_fp": point["ece"], "delta_point": point, "delta_ci95": ci,
           "margin": MARGIN, "VERDICT": verdict}
    Path(out_path or (ROOT / "results/round2_metrics.json")).write_text(json.dumps(rep, indent=1, default=float))
    for a in (tern, ctrl):
        m = a["rt_test"]
        print(f"{a['arm']:8s} gate AUROC {a['gate']['auroc_rt_val']:.3f} (re-verified {a['gate_reverified_auroc']:.3f}) "
              f"PASS={a['gate']['PASS']} | RAGTruth test F1 {m['f1_hallucinated']:.3f} AUROC {m['auroc']:.3f} "
              f"ECE {m['ece']:.3f} Brier {m['brier']:.3f} | GB heldout acc {a['gb_heldout']['accuracy']:.3f}")
    print("dECE (tern - fp) = %.4f  CI95 [%.4f, %.4f]" % (point["ece"], *ci["ece"]))
    print("VERDICT:", verdict)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
