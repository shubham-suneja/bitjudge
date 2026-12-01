"""Round-4 evaluation (ROUND4_BRIEF.md §3–4), applied mechanically.

Usage:
  python3 eval_round4.py gate <run_dir> [<run_dir> ...]   -> results/round4_gate.json (+ hash line in PREREG.sha256)
  python3 eval_round4.py full <run_dir> [<run_dir> ...]   -> results/round4_metrics.json (requires the gate file)
Each run_dir is one vast instance's pulled run (out/<arm>/seed<s>/student_*.jsonl). Arms: ternary = bitnet, control = qwen.
The gate is computed and frozen BEFORE any test-set metric is computed ("full" refuses to run without it).

Statistics: every CI is a two-level percentile bootstrap (B = 2000): source documents resampled with replacement
(shared across arms -> paired), and within each arm the seeds resampled with replacement.
Gate per arm: G = mean over seeds of AUROC on the 2,974-response gate set.
  PASS if G >= 0.85; FAIL if CI95 upper < 0.85; otherwise BORDERLINE.
Parity: dG = G(ternary) - G(control); holds if its CI95 lies inside [-0.02, +0.02].
Q2: dECE = mean_s ECE(ternary_s) - mean_s ECE(control_s) on RAGTruth test; margin 0.02:
  CI95 upper <= +0.02 -> SURVIVES; CI95 lower > 0 -> DEGRADES; else INCONCLUSIVE.
Decision table:
  both PASS                                   -> Q2 interpreted
  neither FAIL, >= 1 BORDERLINE, parity holds -> Q2 interpreted ("capability-matched near the gate")
  neither FAIL, >= 1 BORDERLINE, no parity    -> Q2 not answered (near the gate, capability not matched)
  exactly one FAIL                            -> CAPABILITY result for that arm; Q2 not answered
  both FAIL                                   -> NEGATIVE; Q2 not answered
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ragtruth"))
import score_rt as RT  # noqa: E402

THR, PARITY, MARGIN, B, SEED = 0.85, 0.02, 0.02, 2000, 20261009
ARMS = {"ternary": "bitnet", "control": "qwen"}
DATA = ROOT / "kaggle/r4_dataset"
RES = Path(__import__("os").environ.get("R4_RESULTS_DIR", ROOT / "results"))     # override only for tests
GATE_OUT, FULL_OUT = RES / "round4_gate.json", RES / "round4_metrics.json"
PREREG = ROOT / "groundbench/PREREG.sha256" if RES == ROOT / "results" else RES / "PREREG.test"


def auroc(p, y):
    r = rankdata(p)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def collect(runs, name):
    """{arm: {seed: {pair_id: p_true}}} over all run dirs; a seed must appear exactly once."""
    P = {a: {} for a in ARMS}
    for run in runs:
        for a, d in ARMS.items():
            for sd in sorted((Path(run) / "out" / d).glob("seed*")):
                s = int(sd.name[4:])
                f = sd / f"student_{name}.jsonl"
                if not f.exists():
                    continue
                assert s not in P[a], f"seed {s} of {a} appears twice"
                P[a][s] = {r["pair_id"]: r["probs"]["q"]["true"] for r in map(json.loads, open(f))}
    return P


def matrix(P, ids):
    return {a: (sorted(P[a]), np.array([[P[a][s][i] for i in ids] for s in sorted(P[a])])) for a in P}


def clusters(src_of, ids):
    g = {}
    for k, i in enumerate(ids):
        g.setdefault(src_of[i], []).append(k)
    return [np.array(v) for _, v in sorted(g.items())]


def boot(M, y, groups, stat, rng):
    """Two-level bootstrap of {arm: mean_s stat(p_s, y)}; returns point values and an array of draws per arm."""
    point = {a: float(np.mean([stat(p, y) for p in M[a][1]])) for a in M}
    draws = {a: [] for a in M}
    for _ in range(B):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        yy = y[idx]
        for a in M:
            per_seed = np.array([stat(p[idx], yy) for p in M[a][1]])
            draws[a].append(per_seed[rng.integers(0, len(per_seed), len(per_seed))].mean())
    return point, {a: np.array(v) for a, v in draws.items()}


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def gate(runs):
    gold = json.load(open(DATA / "gold_gate.json"))
    src = json.load(open(DATA / "gate_sources.json"))
    ids = sorted(gold)
    y = np.array([gold[i] for i in ids])
    M = matrix(collect(runs, "gate"), ids)
    point, draws = boot(M, y, clusters(src, ids), auroc, np.random.default_rng(SEED))
    out = {"n_gate": len(ids), "n_hallucinated": int(y.sum()), "threshold": THR, "arms": {}}
    for a in ARMS:
        lo, hi = ci(draws[a])
        res = "PASS" if point[a] >= THR else ("FAIL" if hi < THR else "BORDERLINE")
        out["arms"][a] = {"seeds": M[a][0], "G": point[a], "ci95": [lo, hi], "result": res,
                          "per_seed_auroc": {int(s): auroc(p, y) for s, p in zip(*M[a])}}
    d = draws["ternary"] - draws["control"]
    dpt = point["ternary"] - point["control"]
    out["parity"] = {"dG_tern_minus_ctrl": dpt, "ci95": ci(d), "margin": PARITY,
                     "holds": bool(ci(d)[0] >= -PARITY and ci(d)[1] <= PARITY)}
    out["computed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    GATE_OUT.write_text(json.dumps(out, indent=1))
    with open(PREREG, "a") as f:
        f.write(f"round-4 gate frozen {out['computed_utc']} (before any test metric)\n"
                f"{hashlib.sha256(GATE_OUT.read_bytes()).hexdigest()}  {GATE_OUT.relative_to(ROOT) if RES == ROOT / "results" else GATE_OUT}\n")
    for a in ARMS:
        g = out["arms"][a]
        print(f"{a:8s} G {g['G']:.4f} CI95 [{g['ci95'][0]:.4f}, {g['ci95'][1]:.4f}] -> {g['result']}  per seed {g['per_seed_auroc']}")
    print("parity dG %.4f CI95 [%.4f, %.4f] holds=%s" % (dpt, *out["parity"]["ci95"], out["parity"]["holds"]))


def full(runs):
    assert GATE_OUT.exists(), "gate must be computed and frozen first (eval_round4.py gate ...)"
    g = json.load(open(GATE_OUT))
    res = {a: g["arms"][a]["result"] for a in ARMS}
    G = RT.gold()
    ids = sorted(G)
    y = np.array([G[i]["y"] for i in ids])
    M = matrix(collect(runs, "rt"), ids)
    for a in ARMS:
        assert M[a][0] == g["arms"][a]["seeds"], "test seeds differ from gate seeds"
    groups = clusters({i: G[i]["source"] for i in ids}, ids)
    rep = {"gate": g, "test": {}, "delta": {}}
    for key, fn in (("ece", lambda p, yy: RT.metrics(p, yy)["ece"]), ("auroc", auroc),
                    ("brier", lambda p, yy: float(((p - yy) ** 2).mean())),
                    ("f1_hallucinated", lambda p, yy: RT.metrics(p, yy)["f1_hallucinated"])):
        point, draws = boot(M, y, groups, fn, np.random.default_rng(SEED + 1))
        for a in ARMS:
            rep["test"].setdefault(a, {})[key] = {"mean_over_seeds": point[a], "ci95": ci(draws[a])}
        rep["delta"][key] = {"tern_minus_ctrl": point["ternary"] - point["control"],
                             "ci95": ci(draws["ternary"] - draws["control"])}
    for a in ARMS:
        rep["test"][a]["per_seed"] = {int(s): RT.metrics(p, y) for s, p in zip(*M[a])}
        rep["test"][a]["per_task_f1_mean"] = {
            t: float(np.mean([RT.metrics(p[m], y[m])["f1_hallucinated"] for p in M[a][1]]))
            for t in ("QA", "Summary", "Data2txt") for m in [np.array([G[i]["task"] == t for i in ids])]}
    lo, hi = rep["delta"]["ece"]["ci95"]
    q2 = "SURVIVES (non-inferior, margin 0.02)" if hi <= MARGIN else ("DEGRADES" if lo > 0 else "INCONCLUSIVE")
    vals = list(res.values())
    if all(v == "PASS" for v in vals):
        verdict = f"Q2 interpreted (both arms PASS): calibration {q2}"
    elif "FAIL" not in vals and g["parity"]["holds"]:
        verdict = f"Q2 interpreted (capability-matched near the gate: {res}, parity holds): calibration {q2}"
    elif "FAIL" not in vals:
        verdict = f"Q2 NOT answered: near the gate ({res}) and capability parity does not hold"
    elif vals.count("FAIL") == 1:
        verdict = f"CAPABILITY result: {[a for a in ARMS if res[a] == 'FAIL'][0]} arm FAILS the gate ({res}); Q2 not answered"
    else:
        verdict = "NEGATIVE: both arms FAIL the gate; Q2 not answered"
    rep["q2_reading_if_interpreted"] = q2
    rep["VERDICT"] = verdict
    FULL_OUT.write_text(json.dumps(rep, indent=1, default=float))
    for a in ARMS:
        t = rep["test"][a]
        print(f"{a:8s} gate {res[a]:10s} | test mean over {len(M[a][0])} seeds: F1 {t['f1_hallucinated']['mean_over_seeds']:.3f} "
              f"AUROC {t['auroc']['mean_over_seeds']:.3f} ECE {t['ece']['mean_over_seeds']:.4f} CI95 {[round(x, 4) for x in t['ece']['ci95']]}")
    print("dECE (tern - ctrl) = %.4f CI95 [%.4f, %.4f]" % (rep["delta"]["ece"]["tern_minus_ctrl"], lo, hi))
    print("VERDICT:", verdict)


if __name__ == "__main__":
    {"gate": gate, "full": full}[sys.argv[1]](sys.argv[2:])
