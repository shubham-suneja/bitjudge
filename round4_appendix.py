"""Round-4 appendix (REVIEW_EXTERNAL D3): the two descriptive numbers ROUND4_RESULT.md reports that are absent from the
hashed results/round4_metrics.json — GROUNDBENCH heldout accuracy and the exploratory per-student Platt test ECE —
recomputed per seed from the raw pulled predictions. Writes results/round4_metrics_appendix.json (round4_metrics.json is
left untouched). Same estimators as eval_round2.py (arm_block): Platt fit on the platt slice (gold), applied to RAGTruth
test; GROUNDBENCH heldout_test 4-way accuracy via evaluate.core.

Usage: python3 round4_appendix.py <run_dir> [<run_dir> ...]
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
from eval_round2 import fit_platt, load  # noqa: E402

ARMS = {"ternary": "bitnet", "control": "qwen"}


def main(runs):
    G = RT.gold()
    ids = sorted(G)
    y = np.array([G[i]["y"] for i in ids])
    gp = json.load(open(ROOT / "kaggle/r4_dataset/gold_platt.json"))
    bench = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "groundbench/groundbench.jsonl").open()}
    hid = sorted(i for i, c in bench.items() if c["split"] == "heldout_test")
    yy = np.array([E.LABELS.index(bench[i]["label"]) for i in hid])
    rep = {"source": "raw per-seed predictions under " + ", ".join(Path(r).name for r in runs), "arms": {}}
    for a, d in ARMS.items():
        per = {}
        for run in runs:
            for sd in sorted((Path(run) / "out" / d).glob("seed*")):
                st = load(sd / "student_rt.jsonl")
                p = np.array([st[i]["probs"]["q"]["true"] for i in ids])
                spl = [r for r in map(json.loads, open(sd / "student_platt.jsonl")) if r["pair_id"] in gp]
                prm = fit_platt(np.array([r["probs"]["q"]["true"] for r in spl]), np.array([gp[r["pair_id"]] for r in spl]))
                sg = load(sd / "student_gb.jsonl")
                P = np.array([[sg[i]["probs"]["verdict"][k] for k in E.LABELS] for i in hid])
                per[int(sd.name[4:])] = {"rt_test_ece_raw": RT.metrics(p, y)["ece"],
                                         "rt_test_ece_platt_exploratory": RT.metrics(RT.platt(p, prm), y)["ece"],
                                         "platt": prm, "gb_heldout_accuracy": E.core(P, yy)["accuracy"]}
        assert sorted(per) == list(range(8)), f"{a}: seeds {sorted(per)}"
        rep["arms"][a] = {"per_seed": per,
                          "mean_rt_test_ece_platt_exploratory": float(np.mean([v["rt_test_ece_platt_exploratory"] for v in per.values()])),
                          "mean_gb_heldout_accuracy": float(np.mean([v["gb_heldout_accuracy"] for v in per.values()])),
                          "n_gb_heldout": len(hid)}
        print(a, {k: round(v, 4) for k, v in rep["arms"][a].items() if isinstance(v, float)})
    out = ROOT / "results/round4_metrics_appendix.json"
    out.write_text(json.dumps(rep, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
