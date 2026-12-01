#!/usr/bin/env python3
"""Baseline study analysis (PROTOCOL.md §7–8). Every reported number comes from here -> results/baselines_metrics.json.

  python3 baselines/analyze.py [<run_dir>]      run_dir default: newest baselines/runs/*_real

Rows: ours (8-seed mean, stored round-4 predictions), ours seed 6, teacher raw / +frozen Platt (stored), and every
baseline found in <run_dir>/out/<key>/subset.jsonl (logit and verbalized elicitation scored separately).
Metrics: ragtruth/score_rt.metrics (F1 on hallucinated @ p >= .5, AUROC, 15-bin ECE, Brier, ...).
CIs: cluster bootstrap over source documents, B = 2000, seed 20261014; for ours additionally seeds resampled (two-level,
as eval_round4.py). Paired differences ours - baseline share the source resample.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "ragtruth")]
import score_rt as RT  # noqa: E402
from eval_round2 import fit_platt  # noqa: E402

B, SEED = 2000, 20261014
KEYS = ["auroc", "f1_hallucinated", "ece", "brier", "precision", "recall", "balanced_accuracy", "pred_pos_rate"]
HEAD = ["f1_hallucinated", "auroc", "ece", "brier"]
BASELINES = ["qwen2.5-1.5b", "llama3.2-1b", "gemma2-2b", "llama3.2-3b", "phi3.5-mini", "bitnet-2b4t",
             "qwen2.5-7b", "llama3.1-8b", "minicheck-7b"]
PARAMS_B = {"qwen2.5-1.5b": 1.54, "llama3.2-1b": 1.24, "gemma2-2b": 2.61, "llama3.2-3b": 3.21, "phi3.5-mini": 3.82,
            "bitnet-2b4t": 2.41, "qwen2.5-7b": 7.62, "llama3.1-8b": 8.03, "minicheck-7b": 7.74}   # PROTOCOL.md §3


def jl(p):
    return [json.loads(l) for l in open(p)]


def metrics(p, y):
    m = RT.metrics(np.asarray(p, float), np.asarray(y))
    return {k: m[k] for k in KEYS}


def main(run):
    sub = jl(ROOT / "baselines/subset.jsonl")
    ids = [r["pair_id"] for r in sub]
    y = np.array([r["y"] for r in sub]); task = np.array([r["task"] for r in sub])
    src = [r["source"] for r in sub]
    plat = jl(ROOT / "baselines/platt.jsonl"); pid = [r["pair_id"] for r in plat]; py = np.array([r["y"] for r in plat])
    groups = {}
    for k, s in enumerate(src):
        groups.setdefault(s, []).append(k)
    groups = [np.array(v) for _, v in sorted(groups.items())]
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(B)]
    seed_draws = [rng.integers(0, 8, 8) for _ in range(B)]

    # ---------------- predictions: name -> (P [n_seeds, n] , P_platt [n_seeds, 300] or None, meta)
    rows = {}
    ours, ours_pl = {}, {}
    for f in sorted((ROOT / "vast/runs").glob("r4_*_real_s*/out/bitnet/seed*/student_rt.jsonl")):
        s = int(f.parent.name[4:])
        ours[s] = {r["pair_id"]: r["probs"]["q"]["true"] for r in jl(f)}
        ours_pl[s] = {r["pair_id"]: r["probs"]["q"]["true"] for r in jl(f.parent / "student_platt.jsonl")}
    assert sorted(ours) == list(range(8))
    rows["ours (8-seed mean)"] = (np.array([[ours[s][i] for i in ids] for s in range(8)]),
                                  np.array([[ours_pl[s][i] for i in pid] for s in range(8)]))
    rows["ours seed 6 (demo)"] = (np.array([[ours[6][i] for i in ids]]), np.array([[ours_pl[6][i] for i in pid]]))
    tea = {r["pair_id"]: r["probs"]["q"]["true"] for r in jl(ROOT / "kaggle/out_label_di/t27_rt_test.jsonl")}
    tpl = json.load(open(ROOT / "teacher/platt_27b_ragtruth.json"))
    pt = np.array([[tea[i] for i in ids]])
    rows["teacher Clef-27B raw"] = (pt, None)
    rows["teacher Clef-27B + frozen Platt"] = (RT.platt(pt, tpl), None)
    extra, d_of = {}, {}
    for key in BASELINES:
        # amendments A6/A7: phi3.5-mini and minicheck-7b re-ran on the separate *_ours instance; a complete re-run there
        # takes precedence (run 3's minicheck subset is partial: host went offline)
        alt = [r / "out" / key for r in sorted((ROOT / "baselines/runs").glob("*_ours")) if (r / "out" / key / "subset.jsonl").exists()]
        d = alt[-1] if alt else Path(run) / "out" / key
        if not (d / "subset.jsonl").exists():
            continue
        S = {r["pair_id"]: r for r in jl(d / "subset.jsonl")}
        Pl = {r["pair_id"]: r for r in jl(d / "platt.jsonl")} if (d / "platt.jsonl").exists() else {}
        missing = [i for i in ids if i not in S]
        assert not missing, f"{key}: {len(missing)} subset items missing"
        lp = np.array([[S[i]["p_logit"] for i in ids]])
        lpp = np.array([[Pl[i]["p_logit"] for i in pid]]) if len(Pl) == len(pid) else None
        rows[f"{key} [logit]"] = (lp, lpp)
        d_of[key] = d.parent.parent.name
        ex = {"params_b": PARAMS_B[key], "meta": json.load(open(d / "subset.jsonl.meta.json"))}
        if key != "minicheck-7b":
            vb = [S[i]["p_verbal"] for i in ids]
            ex["verbal_parse_fail"] = sum(v is None for v in vb) / len(vb)
            ex["verbal_distinct_values"] = len({v for v in vb if v is not None})
            ex["mass_yes_no_median"] = float(np.median([S[i]["mass_yes_no"] for i in ids]))
            ex["top1_not_yes_no"] = float(np.mean([S[i]["top1"].strip("▁Ġ ").lower() not in ("yes", "no") for i in ids]))
            vp = np.array([[0.5 if v is None else v for v in vb]])
            vpp = (np.array([[0.5 if Pl[i]["p_verbal"] is None else Pl[i]["p_verbal"] for i in pid]])
                   if len(Pl) == len(pid) else None)
            rows[f"{key} [verbal]"] = (vp, vpp)
        lat = [S[i]["lat_turn1_s"] for i in ids[5:]]
        ex["latency_s"] = {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95))}
        extra[key] = ex

    # ---------------- point metrics + CIs
    def point(P, idx=None):
        idx = np.arange(len(y)) if idx is None else idx
        return {k: float(np.mean([metrics(p[idx], y[idx])[k] for p in P])) for k in KEYS}

    rep = {"generated_by": "baselines/analyze.py", "run": str(run), "n": len(ids), "n_hallucinated": int(y.sum()),
           "n_sources": len(groups), "B": B, "seed": SEED, "rows": {}, "paired_vs_ours": {}, "extra": extra}
    boot_cache = {}
    for name, (P, PP) in rows.items():
        two = P.shape[0] > 1
        bs = []
        for b in range(B):
            Pb = P[seed_draws[b]] if two else P
            bs.append({k: float(np.mean([metrics(p[draws[b]], y[draws[b]])[k] for p in Pb])) for k in HEAD})
        boot_cache[name] = bs
        r = {"overall": point(P), "ci95": {k: [float(np.percentile([x[k] for x in bs], q)) for q in (2.5, 97.5)]
                                           for k in HEAD},
             "per_task": {t: point(P, np.where(task == t)[0]) for t in sorted(set(task))}}
        if PP is not None:                                    # secondary: Platt fit on the platt slice, applied to subset
            fits = [fit_platt(pp, py) for pp in PP]
            Q = np.array([RT.platt(p, f) for p, f in zip(P, fits)])
            r["platt"] = {"fits": fits, "overall": point(Q)}
        rep["rows"][name] = r
    base = "ours (8-seed mean)"
    for name in rows:
        if name.startswith(("ours", "teacher")):
            continue
        rep["paired_vs_ours"][name] = {
            k: {"diff": rep["rows"][base]["overall"][k] - rep["rows"][name]["overall"][k],
                "ci95": [float(np.percentile([a[k] - c[k] for a, c in zip(boot_cache[base], boot_cache[name])], q))
                         for q in (2.5, 97.5)]} for k in HEAD}
    # ---------------- latency / cost
    costs = json.load(open(ROOT / "baselines/cost_rates.json"))
    dph = float(open(Path(run) / "instance.txt").read().split()[1]) if (Path(run) / "instance.txt").exists() else None
    lc = {}
    for key, ex in extra.items():
        lc[key] = {"latency_median_s": ex["latency_s"]["median"], "hardware": f"RTX 4090 (vast, {d_of[key]}), batch 1",
                   "usd_per_100k": None if dph is None else ex["latency_s"]["median"] * 1e5 / 3600 * dph}
    ours_runs = sorted((ROOT / "baselines/runs").glob("*_ours"))          # amendment A4: ours-gpu runs on its own instance
    ours_dir = ours_runs[-1] if ours_runs else Path(run)
    ours_dph = float(open(ours_dir / "instance.txt").read().split()[1]) if (ours_dir / "instance.txt").exists() else dph
    for tag, f, hw, rate in (("ours GPU", ours_dir / "out/ours-gpu/subset.jsonl", f"RTX 4090 (vast, {ours_dir.name}), batch 1", ours_dph),
                             ("ours CPU", ROOT / "baselines/ours_cpu/subset.jsonl",
                              "Ryzen 5 3600, 12 threads, PyTorch path", costs.get("cpu_box_usd_per_hour"))):
        if f.exists():
            L = jl(f)
            lat = [r["lat_turn1_s"] if "lat_turn1_s" in r else r["latency_s"] for r in L][5:]
            med = float(np.median(lat))
            lc[tag] = {"latency_median_s": med, "p95": float(np.percentile(lat, 95)), "hardware": hw, "n": len(L),
                       "cpu_or_gpu_hours_per_100k": med * 1e5 / 3600,
                       "usd_per_100k": None if rate is None else med * 1e5 / 3600 * rate}
            if tag == "ours GPU":                      # GPU reproduction check of the stored seed-6 eval predictions
                g = {r["pair_id"]: r["p_logit"] for r in L}
                dd = np.array([abs(g[i] - ours[6][i]) for i in ids if i in g])
                lc[tag]["vs_stored_seed6"] = {"median_abs": float(np.median(dd)), "max_abs": float(dd.max()),
                                              "verdict_flips": int(sum((g[i] >= .5) != (ours[6][i] >= .5)
                                                                       for i in ids if i in g))}
    lc["teacher"] = {"latency_median_s": float(np.median([r["seconds"] for r in jl(ROOT / "kaggle/out_label_di/t27_rt_test.jsonl")
                                                          if r["pair_id"] in set(ids)])),
                     "hardware": "Kaggle 2x T4, nf4 (different hardware; not comparable)", "usd_per_100k": None}
    rep["latency_cost"] = {"vast_usd_per_hour": dph, "rates": costs, "rows": lc}
    out = Path(__import__("os").environ.get("BL_OUT", ROOT / "results/baselines_metrics.json"))   # override: tests only
    json.dump(rep, open(out, "w"), indent=1)
    print(f"wrote {out}")
    for name, r in rep["rows"].items():
        o = r["overall"]
        print(f"{name:34s} F1 {o['f1_hallucinated']:.3f} AUROC {o['auroc']:.3f} ECE {o['ece']:.3f} Brier {o['brier']:.3f}")


if __name__ == "__main__":
    runs = sorted((ROOT / "baselines/runs").glob("*_real")) if len(sys.argv) < 2 else [Path(sys.argv[1])]
    main(runs[-1])
