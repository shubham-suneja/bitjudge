"""Score probe B per PROBE_B_PREREG.md.

Usage: python3 eval_probe_b.py kaggle/out_vN
  expects <dir>/clef27_distill_dev.jsonl and (optionally) <dir>/clefflash_nf4_fidelity.jsonl
"""
import json
import sys
from pathlib import Path

import numpy as np

import evaluate as E

HERE = Path(__file__).resolve().parent


def scored(path):
    rows, _ = E.load(path)
    P, y = E.arrays(rows)
    c, f = E.core(P, y), E.prf(P, y)
    return rows, P, y, c, f


def main(outdir):
    outdir = Path(outdir)
    rep = {}
    rows, P, y, c, f = scored(outdir / "clef27_distill_dev.jsonl")
    ids = {r["id"] for r in rows}
    rep["n"] = len(rows)
    rep["clef27"] = {**c, "per_class": f, "confusion": E.confusion(P, y), "ci95": E.bootstrap(rows, E.core),
                     "by_transform": E.breakdown(rows, lambda r: f"{r['label']}/{r['transform']}"),
                     "reliability": E.ece(P, y)[1],
                     "auroc_weak_vs_ground": E.auroc(P[np.isin(y, [0, 1])][:, 1], y[np.isin(y, [0, 1])] == 1)}
    # Clef-flash (Phase 2, CPU fp32) on exactly the same cases
    flash = [json.loads(l) for l in open(HERE / "results/clef_groundbench.jsonl")]
    tmp = HERE / "results/_flash_same_cases.jsonl"
    tmp.write_text("".join(json.dumps(p) + "\n" for p in flash if p["id"] in ids))
    fr, FP, fy, fc, ff = scored(tmp)
    rep["flash_same_cases"] = {**fc, "per_class": ff, "confusion": E.confusion(FP, fy)}
    wr, ece = f["weakened"]["recall"], c["ece"]
    rep["gate"] = {"weakened_recall": wr, "raw_ece": ece, "pass_weakened": wr >= 0.5, "pass_ece": ece <= 0.10,
                   "PASS": bool(wr >= 0.5 and ece <= 0.10)}
    fid = outdir / "clefflash_nf4_fidelity.jsonl"
    if fid.exists():
        q = {json.loads(l)["id"]: json.loads(l) for l in fid.open()}
        ref = {p["id"]: p for p in flash if p["id"] in q}
        L = E.LABELS
        A = np.array([[q[i]["probs"][k] for k in L] for i in sorted(q)])
        B = np.array([[ref[i]["probs"][k] for k in L] for i in sorted(q)])
        bench = {json.loads(l)["id"]: json.loads(l) for l in (HERE / "groundbench/groundbench.jsonl").open()}
        yy = np.array([L.index(bench[i]["label"]) for i in sorted(q)])
        agree = float(np.mean(A.argmax(1) == B.argmax(1)))
        mad = float(np.abs(A - B).mean())
        rep["fidelity"] = {"n": len(q), "argmax_agreement": agree, "mean_abs_dp": mad,
                           "max_abs_dp": float(np.abs(A - B).max()),
                           "ece_nf4": E.ece(A / A.sum(1, keepdims=True), yy)[0],
                           "ece_fp32": E.ece(B / B.sum(1, keepdims=True), yy)[0],
                           "acc_nf4": float(np.mean(A.argmax(1) == yy)), "acc_fp32": float(np.mean(B.argmax(1) == yy)),
                           "FLAG": bool(agree < 0.90 or mad > 0.05)}
    (HERE / "results/probe_b_metrics.json").write_text(json.dumps(rep, indent=1, default=float))
    g = rep["gate"]
    print(f"n={rep['n']}  27B: acc={c['accuracy']:.3f} mF1={c['macro_f1']:.3f} ECE={c['ece']:.3f} "
          f"Brier={c['brier']:.3f} | weakened recall={wr:.3f}")
    print(f"     flash same cases: acc={fc['accuracy']:.3f} mF1={fc['macro_f1']:.3f} ECE={fc['ece']:.3f} "
          f"weakened recall={ff['weakened']['recall']:.3f}")
    print("GATE:", g)
    print("CI95:", rep["clef27"]["ci95"])
    if "fidelity" in rep:
        print("FIDELITY:", rep["fidelity"])


if __name__ == "__main__":
    main(sys.argv[1])
