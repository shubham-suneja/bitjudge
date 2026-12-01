"""Lane A final evaluation (PHASE3_PREREG.md §4): does calibration survive distillation onto a ternary body?

Headline: RAGTruth test (2,700; Decision Index rule) student vs teacher (Clef-27B nf4 + frozen Platt = the target the
student was distilled from; raw teacher also shown). Secondary: GROUNDBENCH heldout_test (219) student vs teacher
(Clef-27B + frozen 4-class recal). Paired cluster bootstrap over source documents for every student-teacher delta.
Usage: python3 eval_lanea.py kaggle/out_lanea/student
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
from teacher.freeze_recal import apply  # noqa: E402

L = E.LABELS
SEED, N_BOOT = 20261003, 2000


def load(path):
    return {json.loads(l)["pair_id"]: json.loads(l) for l in open(path)}


def paired_boot(fn, groups_idx, n=N_BOOT):
    rng = np.random.default_rng(SEED)
    keys = sorted(groups_idx)
    vals = []
    for _ in range(n):
        idx = np.concatenate([groups_idx[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        vals.append(fn(idx))
    return {k: [round(float(np.percentile([v[k] for v in vals], q)), 4) for q in (2.5, 97.5)] for k in vals[0]}


def ragtruth_block(sdir, T):
    G = RT.gold()
    stu = load(sdir / f"student_rt_T{T}.jsonl")
    tea = load(ROOT / "kaggle/out_label_di/t27_rt_test.jsonl")
    pl = json.load(open(ROOT / "teacher/platt_27b_ragtruth.json"))
    ids = sorted(G)
    assert all(i in stu for i in ids) and all(i in tea for i in ids), "missing RAGTruth rows"
    ps = np.array([stu[i]["probs"]["q"]["true"] for i in ids])
    praw = np.array([tea[i]["probs"]["q"]["true"] for i in ids])
    pt = RT.platt(praw, pl)
    y = np.array([G[i]["y"] for i in ids])
    task = np.array([G[i]["task"] for i in ids])
    groups = {}
    for k, i in enumerate(ids):
        groups.setdefault(G[i]["source"], []).append(k)
    out = {"student": RT.metrics(ps, y), "teacher_platt": RT.metrics(pt, y), "teacher_raw": RT.metrics(praw, y)}
    out["per_task"] = {t: {"student": RT.metrics(ps[task == t], y[task == t]),
                           "teacher_platt": RT.metrics(pt[task == t], y[task == t])} for t in sorted(set(task))}

    def delta(idx):
        a, b = RT.metrics(ps[idx], y[idx]), RT.metrics(pt[idx], y[idx])
        return {f"d_{k}": a[k] - b[k] for k in ("f1_hallucinated", "balanced_accuracy", "auroc", "ece", "brier")}
    out["delta_student_minus_teacher_platt"] = {k: v for k, v in delta(np.arange(len(y))).items()}
    out["delta_ci95"] = paired_boot(delta, groups)
    out["ci95_student"] = paired_boot(lambda idx: {k: RT.metrics(ps[idx], y[idx])[k] for k in
                                                   ("f1_hallucinated", "balanced_accuracy", "auroc", "ece", "brier")}, groups)
    out["fidelity"] = {"argmax_agreement": float(np.mean((ps >= .5) == (pt >= .5))),
                       "mean_abs_dp": float(np.abs(ps - pt).mean()),
                       "mean_kl": float(np.mean(pt * np.log(np.clip(pt, 1e-9, 1) / np.clip(ps, 1e-9, 1)) +
                                                (1 - pt) * np.log(np.clip(1 - pt, 1e-9, 1) / np.clip(1 - ps, 1e-9, 1))))}
    return out


def groundbench_block(sdir, T, split):
    bench = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "groundbench/groundbench.jsonl").open()}
    stu = load(sdir / f"student_gb_T{T}.jsonl")
    th = np.array(json.load(open(ROOT / "teacher/recal_27b.json"))["theta"])
    tfile = {"heldout_test": "kaggle/out_heldout/clef27_heldout_test.jsonl", "distill_dev": "kaggle/out_v2/clef27_distill_dev.jsonl"}[split]
    tea = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / tfile)}
    ids = sorted(i for i, c in bench.items() if c["split"] == split)
    Ps = np.array([[stu[i]["probs"]["verdict"][k] for k in L] for i in ids])
    Pt = apply(np.array([[tea[i]["probs"][k] for k in L] for i in ids]), th)
    y = np.array([L.index(bench[i]["label"]) for i in ids])
    groups = {}
    for k, i in enumerate(ids):
        groups.setdefault(bench[i]["excerpt_source_id"], []).append(k)

    def core(P, idx):
        c = E.core(P[idx], y[idx])
        c["weakened_recall"] = E.prf(P[idx], y[idx])["weakened"]["recall"]
        return c
    out = {"n": len(ids), "student": {**core(Ps, np.arange(len(y))), "per_class": E.prf(Ps, y),
                                      "confusion": E.confusion(Ps, y)},
           "teacher_recal": {**core(Pt, np.arange(len(y))), "per_class": E.prf(Pt, y)}}

    def delta(idx):
        a, b = core(Ps, idx), core(Pt, idx)
        return {f"d_{k}": a[k] - b[k] for k in ("accuracy", "macro_f1", "ece", "brier", "weakened_recall")}
    out["delta_student_minus_teacher"] = delta(np.arange(len(y)))
    out["delta_ci95"] = paired_boot(delta, groups)
    out["fidelity"] = {"argmax_agreement": float(np.mean(Ps.argmax(1) == Pt.argmax(1))),
                       "mean_kl": float(np.mean(np.sum(Pt * np.log(np.clip(Pt, 1e-9, 1) / np.clip(Ps, 1e-9, 1)), 1)))}
    real = np.array([bench[i]["subset"] == "real" for i in ids])
    if real.any():
        out["real_cases"] = {"n": int(real.sum()), "student_correct": int((Ps[real].argmax(1) == y[real]).sum()),
                             "teacher_correct": int((Pt[real].argmax(1) == y[real]).sum())}
    return out


def main(sdir):
    sdir = Path(sdir)
    sel = json.load(open(sdir / "selection.json"))
    T = int(sel["best_T"])
    rep = {"selected_T": T, "val_kl": sel["val"]}
    rep["ragtruth_test"] = ragtruth_block(sdir, T)
    rep["groundbench_heldout"] = groundbench_block(sdir, T, "heldout_test")
    rep["groundbench_dev_(selection-contaminated)"] = groundbench_block(sdir, T, "distill_dev")
    # temperature sensitivity (all T; selected one marked)
    sens = {}
    for Tk in sorted(int(k) for k in sel["val"]):
        d = sdir if Tk == T else sdir / "all_T"
        if (d / f"student_rt_T{Tk}.jsonl").exists():
            r = ragtruth_block(d, Tk) if Tk == T else None
            if r is None:
                ids = sorted(RT.gold())
                st = load(d / f"student_rt_T{Tk}.jsonl")
                ps = np.array([st[i]["probs"]["q"]["true"] for i in ids])
                yy = np.array([RT.gold()[i]["y"] for i in ids])
                r = {"student": RT.metrics(ps, yy)}
            sens[Tk] = {k: round(r["student"][k], 4) for k in ("f1_hallucinated", "ece", "brier", "auroc")}
    rep["temperature_sensitivity_ragtruth"] = sens
    (ROOT / "results/lanea_metrics.json").write_text(json.dumps(rep, indent=1, default=float))
    rt, gb = rep["ragtruth_test"], rep["groundbench_heldout"]
    print(f"selected T={T}")
    for who in ("teacher_raw", "teacher_platt", "student"):
        m = rt[who]
        print(f"RAGTruth {who:14s} F1={m['f1_hallucinated']:.3f} BAcc={m['balanced_accuracy']:.3f} "
              f"AUROC={m['auroc']:.3f} ECE={m['ece']:.3f} Brier={m['brier']:.3f}")
    print("RAGTruth delta (student - teacher_platt):", {k: round(v, 4) for k, v in rt["delta_student_minus_teacher_platt"].items()})
    print("  CI95:", rt["delta_ci95"])
    print("  fidelity:", rt["fidelity"])
    for who in ("teacher_recal", "student"):
        m = gb[who]
        print(f"GROUNDBENCH heldout {who:13s} acc={m['accuracy']:.3f} mF1={m['macro_f1']:.3f} ECE={m['ece']:.3f} "
              f"Brier={m['brier']:.3f} weakR={m['weakened_recall']:.3f}")
    print("GB delta:", {k: round(v, 4) for k, v in gb["delta_student_minus_teacher"].items()}, "CI95", gb["delta_ci95"])
    print("T sensitivity:", sens)


if __name__ == "__main__":
    main(sys.argv[1])
