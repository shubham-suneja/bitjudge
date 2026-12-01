"""Paper statistics that are quoted in prose docs but were never written to a results JSON (PAPER_PLAN §6 ⚠ rows), all
recomputed from raw prediction files with the project's own scorer (ragtruth/score_rt.py) and bootstrap conventions.
Writes results/paper_stats.json. Run from bitjudge/: paper/.venv/bin/python paper/compute_paper_stats.py

Contents:
  teacher_rt_test        raw Clef-27B nf4 and +frozen-Platt metrics with source-cluster bootstrap CIs (score_rt.score)
  round1_val_gate        round-1 student val AUROC (RAGTruth val 300), CI
  prior_only_rt_test     task-base-rate predictor on RAGTruth test (LANEA diagnostic)
  gate_cis_r2_r3         rounds 2 and 3 (run 2, seed 0) val-gate AUROC CIs + paired arm difference (source-cluster bootstrap)
  round4_extra           seed-drop sensitivity of dECE, evaluation counts, best-epoch-after-plateau counts, adapter params
  reliability_r4         15-bin reliability curves on RAGTruth test: per seed per arm + teacher+Platt
  baselines (mode)       `compute_paper_stats.py baselines`: from results/baselines_metrics.json (baselines/analyze.py)
                         writes paper/baselines_table.tex + paper/baselines_macros.tex and paper_stats.json["baselines"]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ragtruth"))
import score_rt as RT  # noqa: E402

B, SEED = 2000, 20261013
R4 = sorted(p for p in (ROOT / "vast/runs").glob("r4_*_real_s*") if (p / "out").exists() and any((p / "out").iterdir()))
ARMS = {"ternary": "bitnet", "control": "qwen"}


def load(p):
    return {r["pair_id"]: r for r in map(json.loads, open(p))}


def auroc(p, y):
    from scipy.stats import rankdata
    r = rankdata(p)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def val_meta():
    """RAGTruth val ids -> source document (val pair ids are rt-val-<response id>)."""
    R = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "ragtruth/raw/response.jsonl").open()}
    gold = json.load(open(ROOT / "kaggle/r4_dataset/gold_rt_val.json"))
    return gold, {i: R[i.split("rt-val-")[1]]["source_id"] for i in gold}


def groups_of(ids, src):
    g = {}
    for k, i in enumerate(ids):
        g.setdefault(src[i], []).append(k)
    return [np.array(v) for _, v in sorted(g.items())]


def val_gate(files, key):
    """{name: file} -> point AUROC + CI per file, and paired difference of the first two (shared resamples).
    Each call gets its own generator seeded from (SEED, key), so results do not depend on call order."""
    rng = np.random.default_rng([SEED, sum(map(ord, key))])
    gold, src = val_meta()
    ids = sorted(gold)
    y = np.array([gold[i] for i in ids])
    P = {n: np.array([load(f)[i]["probs"]["q"]["true"] for i in ids]) for n, f in files.items()}
    gr = groups_of(ids, src)
    draws = {n: [] for n in P}
    for _ in range(B):
        idx = np.concatenate([gr[j] for j in rng.integers(0, len(gr), len(gr))])
        for n in P:
            draws[n].append(auroc(P[n][idx], y[idx]))
    out = {n: {"auroc": auroc(P[n], y), "ci95": ci(draws[n]), "file": str(Path(f).relative_to(ROOT))} for n, f in files.items()}
    names = list(P)
    if len(names) == 2:
        d = np.array(draws[names[0]]) - np.array(draws[names[1]])
        out["paired_diff"] = {"what": f"{names[0]} - {names[1]}", "point": out[names[0]]["auroc"] - out[names[1]]["auroc"],
                              "ci95": ci(d)}
    out["n"], out["n_hallucinated"], out["n_sources"] = len(ids), int(y.sum()), len(gr)
    return out


BF16 = Path.home() / ".cache/huggingface/hub/models--microsoft--bitnet-b1.58-2B-4T-bf16/snapshots/276681394656abdadb8e80e5b2c3db5e5d7fcaff/model.safetensors"
TEACHER_PARAMS = 27.4e9   # Cloudflare/clef HF metadata, recorded in PROBE_B_PREREG.md (hashed 2026-10-03); backbone only


def headline(rep):
    """Abstract-level figures for the 'can you build it' framing: student vs teacher ratios, per-task F1 gaps,
    parameters the student executes, and measured on-disk sizes."""
    import math
    import struct
    m4 = json.load(open(ROOT / "results/round4_metrics.json"))["test"]
    tea = rep["teacher_rt_test"]["platt"]
    hdr = open(BF16, "rb")
    shapes = json.loads(hdr.read(struct.unpack("<Q", hdr.read(8))[0]))
    dstar_plus2 = 15 + 2                      # layers 0..16 run: 15 frozen + 2 LoRA layers
    body_total, body_used = 0, 0
    for k, v in shapes.items():
        if k == "__metadata__":
            continue
        c = math.prod(v["shape"])
        body_total += c
        lm = re.search(r"layers\.(\d+)\.", k)
        if (lm and int(lm.group(1)) < dstar_plus2) or "embed_tokens" in k:
            body_used += c
    tp = [t for t in rep["round4_extra"]["trainable_params"] if t["arm"] == "bitnet"][0]
    executed = body_used + tp["adapter"] + tp["head"]
    size = lambda p: (ROOT / p).stat().st_size  # noqa: E731
    head_ckpt = sorted((ROOT / "vast/runs").glob("r4_*_real_s*/out/bitnet/best_seed*.pt"))
    return {
        "auroc_student_over_teacher": m4["ternary"]["auroc"]["mean_over_seeds"] / tea["overall"]["auroc"],
        "f1": {"student": m4["ternary"]["f1_hallucinated"]["mean_over_seeds"], "teacher_platt": tea["overall"]["f1_hallucinated"]},
        "per_task_f1": {t: {"student": m4["ternary"]["per_task_f1_mean"][t], "teacher_platt": tea["per_task"][t]["f1_hallucinated"],
                            "gap": tea["per_task"][t]["f1_hallucinated"] - m4["ternary"]["per_task_f1_mean"][t]}
                        for t in ("QA", "Summary", "Data2txt")},
        "params": {"body_total": body_total, "body_executed_layers_0_16_plus_embeddings": body_used,
                   "trainable_adapter": tp["adapter"], "trainable_head": tp["head"], "student_executed_total": executed,
                   "teacher_backbone": TEACHER_PARAMS, "student_over_teacher": executed / TEACHER_PARAMS,
                   "note": "teacher count from HF metadata (PROBE_B_PREREG.md); excludes its joint head"},
        "disk_bytes": {"body_full_depth_TQ2_0_gguf": size("latency/models/bitnet-2b4t-TQ2_0.gguf"),
                       "body_full_depth_I2_S_gguf": size("latency/models/bitnet-2b4t-i2s-official/ggml-model-i2_s.gguf"),
                       "adapter_plus_head_fp32_checkpoint": head_ckpt[0].stat().st_size,
                       "note": "measured files; the GGUFs hold all 30 layers (the student runs 17), so a truncated body would be smaller"},
    }


def main():
    rep = {"generated_by": "paper/compute_paper_stats.py", "bootstrap_B": B, "seed": SEED}
    G = RT.gold()
    ids = sorted(G)
    y = np.array([G[i]["y"] for i in ids])
    task = np.array([G[i]["task"] for i in ids])

    # teacher (score_rt.score: its own seed/B, the convention used for the LANEA numbers)
    tea = list(map(json.loads, open(ROOT / "kaggle/out_label_di/t27_rt_test.jsonl")))
    pl = json.load(open(ROOT / "teacher/platt_27b_ragtruth.json"))
    rep["teacher_rt_test"] = {"raw": RT.score(tea), "platt": RT.score(tea, prm=pl),
                              "file": "kaggle/out_label_di/t27_rt_test.jsonl"}
    print("teacher F1", rep["teacher_rt_test"]["raw"]["overall"]["f1_hallucinated"], rep["teacher_rt_test"]["raw"]["ci95"]["f1_hallucinated"])

    # task-prior-only predictor: p = each task's hallucination base rate on the test split (LANEA diagnostic)
    base = {t: float(y[task == t].mean()) for t in set(task)}
    pp = np.array([base[t] for t in task])
    rep["prior_only_rt_test"] = {"definition": "p = test-split base rate of the item's task", "base_rates": base,
                                 **{k: RT.metrics(pp, y)[k] for k in ("f1_hallucinated", "auroc")}}
    print("prior-only", rep["prior_only_rt_test"])

    rep["round1_val_gate"] = val_gate({"round1_ternary": ROOT / "kaggle/out_lanea_v4/student/student_val_T1.jsonl"}, "round1")
    rep["teacher_val_gate"] = val_gate({"teacher_raw": ROOT / "kaggle/out_label_di/t27_val.jsonl"}, "teacher_val")
    print("teacher val", rep["teacher_val_gate"]["teacher_raw"]["auroc"])
    rep["gate_cis_r2_r3"] = {
        "round2": val_gate({"ternary": ROOT / "kaggle/out_r2_ternary/r2/student_val.jsonl",
                            "control": ROOT / "kaggle/out_r2_control/r2/student_val.jsonl"}, "round2"),
        "round3_run2_seed0": val_gate({"ternary": ROOT / "vast/runs/20261009T035518Z_real/out/bitnet/student_val.jsonl",
                                       "control": ROOT / "vast/runs/20261009T035518Z_real/out/qwen/student_val.jsonl"}, "round3")}
    for k, v in rep["gate_cis_r2_r3"].items():
        print(k, {n: (round(v[n]["auroc"], 4), [round(x, 3) for x in v[n]["ci95"]]) for n in ("ternary", "control")},
              "diff", round(v["paired_diff"]["point"], 4), [round(x, 3) for x in v["paired_diff"]["ci95"]])

    # round 4 extras
    ece = {a: {} for a in ARMS}
    P4 = {a: {} for a in ARMS}
    ev, after, adapters = {a: {} for a in ARMS}, {a: [] for a in ARMS}, set()
    for run in R4:
        for a, d in ARMS.items():
            for sd in sorted((run / "out" / d).glob("seed*")):
                s = int(sd.name[4:])
                st = load(sd / "student_rt.jsonl")
                P4[a][s] = np.array([st[i]["probs"]["q"]["true"] for i in ids])
                ece[a][s] = RT.metrics(P4[a][s], y)["ece"]
                tr = json.load(open(run / "out" / d / f"train_seed{s}.json"))
                ev[a][s] = len(tr["history"])
                best = min(tr["history"], key=lambda h: h["val_kl"])["epoch"]
                if best > tr["plateau_epoch"]:
                    after[a].append(s)
            for lg in (run / "logs").glob(f"{d}_seed*.log"):
                m = re.search(r"trainable (\d+) adapter \+ (\d+) head", lg.read_text())
                if m:
                    adapters.add((d, int(m.group(1)), int(m.group(2))))
    from scipy import stats
    g4 = json.load(open(ROOT / "results/round4_gate.json"))["arms"]
    dg = np.array([g4["ternary"]["per_seed_auroc"][str(k)] - g4["control"]["per_seed_auroc"][str(k)] for k in range(8)])
    tci = stats.t.interval(0.95, len(dg) - 1, loc=dg.mean(), scale=dg.std(ddof=1) / np.sqrt(len(dg)))
    hi = sorted(ece["control"], key=lambda s: -ece["control"][s])[:2]
    m_t = np.mean(list(ece["ternary"].values()))
    rep["round4_extra"] = {
        "per_seed_test_ece": ece,
        "dECE_point": float(m_t - np.mean(list(ece["control"].values()))),
        "dECE_drop_two_highest_control_seeds": {"dropped": hi, "point": float(m_t - np.mean([v for s, v in ece["control"].items() if s not in hi]))},
        "dG_paired_t_interval_by_seed_index": {"note": "seeds paired by index (same host, same init seed id); cross-check only",
                                                "mean": float(dg.mean()), "ci95": [float(tci[0]), float(tci[1])]},
        "evaluations_per_seed": ev, "evaluations_total": {a: int(sum(v.values())) for a, v in ev.items()},
        "best_epoch_after_plateau_seeds": after,
        "trainable_params": [{"arm": d, "adapter": n, "head": h} for d, n, h in sorted(adapters)]}
    print("r4 extra", {k: v for k, v in rep["round4_extra"].items() if k != "per_seed_test_ece"})

    # reliability (same binning as score_rt.metrics: confidence max(p,1-p), 15 bins; plus the p-vs-frequency view)
    def rel(p):
        bins = np.minimum((p * 15).astype(int), 14)
        return [{"bin": b, "n": int((bins == b).sum()), "mean_p": float(p[bins == b].mean()) if (bins == b).any() else None,
                 "frac_pos": float(y[bins == b].mean()) if (bins == b).any() else None} for b in range(15)]
    tmap = {r["pair_id"]: r for r in tea}
    pt = RT.platt(np.array([tmap[i]["probs"]["q"]["true"] for i in ids]), pl)
    rep["reliability_r4"] = {"binning": "P(hallucinated) in 15 equal-width bins on RAGTruth test (2,700)",
                             "teacher_platt": rel(pt),
                             "arms": {a: {int(s): rel(p) for s, p in sorted(P4[a].items())} for a in ARMS}}
    rep["headline"] = headline(rep)
    print("headline", rep["headline"])
    out = ROOT / "results/paper_stats.json"
    out.write_text(json.dumps(rep, indent=1, default=float))
    print("wrote", out)


BL_NAMES = {"qwen2.5-1.5b": "Qwen2.5-1.5B-Instruct", "llama3.2-1b": "Llama-3.2-1B-Instruct", "gemma2-2b": "Gemma-2-2B-it",
            "llama3.2-3b": "Llama-3.2-3B-Instruct", "phi3.5-mini": "Phi-3.5-mini-instruct",
            "bitnet-2b4t": "BitNet b1.58 2B4T, prompted", "qwen2.5-7b": "Qwen2.5-7B-Instruct",
            "llama3.1-8b": "Llama-3.1-8B-Instruct", "minicheck-7b": "Bespoke-MiniCheck-7B"}
BL_MACRO = {"qwen2.5-1.5b": "QwenSmall", "llama3.2-1b": "LlamaOne", "gemma2-2b": "Gemma", "llama3.2-3b": "LlamaThree",
            "phi3.5-mini": "Phi", "bitnet-2b4t": "BitnetPrompted", "qwen2.5-7b": "QwenSeven", "llama3.1-8b": "LlamaEight",
            "minicheck-7b": "MiniCheck"}
BL_METRIC = {"f1_hallucinated": "F", "auroc": "A", "ece": "E", "brier": "B"}


def baselines_tex():
    """Paper table + macros for the baseline study; every number from results/baselines_metrics.json."""
    J = json.load(open(ROOT / "results/baselines_metrics.json"))
    rows, lc = J["rows"], J["latency_cost"]["rows"]
    mac = ["% generated by paper/compute_paper_stats.py baselines -- do not edit"]

    def m(name, val):
        mac.append(f"\\newcommand{{\\bl{name}}}{{{val}}}")
    m("N", f"{J['n']:,}".replace(",", "{,}")); m("NHall", J["n_hallucinated"]); m("NSrc", J["n_sources"])
    groups = [("ours (8-seed mean)", "Ours", "ternary judge (ours), 8-seed mean", 1.62),
              ("teacher Clef-27B + frozen Platt", "Teacher", "teacher: Clef-27B NF4 + Platt", 27.4)]
    groups += [(f"{k} [logit]", BL_MACRO[k], BL_NAMES[k], J["extra"][k]["params_b"]) for k in BL_NAMES if f"{k} [logit]" in rows]
    tex = ["% generated by paper/compute_paper_stats.py baselines -- do not edit",
           "\\begin{tabular}{lrcccccc}\\toprule",
           " & params & F1 & AUROC & ECE & Brier & ECE (verbal) & latency (s) \\\\\\midrule"]
    for name, mk, label, pb in groups:
        o = rows[name]["overall"]
        for met, sh in BL_METRIC.items():
            m(f"{mk}{sh}", f"{o[met]:.3f}")
            c = rows[name]["ci95"][met]
            m(f"{mk}{sh}lo", f"{c[0]:.3f}"); m(f"{mk}{sh}hi", f"{c[1]:.3f}")
        k = name.split(" [")[0]
        vb = rows.get(f"{k} [verbal]", {}).get("overall", {}).get("ece")
        if vb is not None:
            m(f"{mk}Ev", f"{vb:.3f}")
        lat = (lc.get("ours GPU") if mk == "Ours" else lc.get(k, {})) or {}
        if lat.get("latency_median_s") is not None:
            m(f"{mk}Lat", f"{lat['latency_median_s']:.3f}")
        if lat.get("usd_per_100k") is not None:
            m(f"{mk}Usd", f"{lat['usd_per_100k']:.2f}")
        if name in J["paired_vs_ours"]:
            for met, sh in BL_METRIC.items():
                d = J["paired_vs_ours"][name][met]
                em = lambda v: f"\\ensuremath{{{v:+.3f}}}"  # noqa: E731  (math minus sign in prose)
                m(f"{mk}D{sh}", em(d["diff"])); m(f"{mk}D{sh}lo", em(d["ci95"][0])); m(f"{mk}D{sh}hi", em(d["ci95"][1]))
        if "platt" in rows[name]:
            m(f"{mk}EPlatt", f"{rows[name]['platt']['overall']['ece']:.3f}")
            m(f"{mk}FPlatt", f"{rows[name]['platt']['overall']['f1_hallucinated']:.3f}")
        lbl = f"\\textbf{{{label}}}" if mk == "Ours" else (f"\\emph{{{label}}}" if mk == "Teacher" else label)
        latv = lat.get("latency_median_s")
        lats = "--" if latv is None else f"{latv:.3f}"
        vbs = "--" if vb is None else f"{vb:.3f}"
        nums = " & ".join(f"{o[x]:.3f}" for x in BL_METRIC)
        tex.append(f"{lbl} & {pb:.2f}B & {nums} & {vbs} & {lats} \\\\" + ("\\midrule" if mk == "Teacher" else ""))
    if lc.get("ours CPU"):
        m("OursCpuLat", f"{lc['ours CPU']['latency_median_s']:.2f}")
        m("OursCpuHours", f"{lc['ours CPU']['cpu_or_gpu_hours_per_100k']:.0f}")
        if lc["ours CPU"].get("usd_per_100k") is not None:
            m("OursCpuUsd", f"{lc['ours CPU']['usd_per_100k']:.2f}")
            m("OursCpuRate", f"{J['latency_cost']['rates']['cpu_box_usd_per_hour']:.2f}")
    m("VastUsdH", f"{J['latency_cost']['vast_usd_per_hour']:.3f}")
    prompted = [k for k in BL_NAMES if k != "minicheck-7b" and f"{k} [logit]" in rows]
    def worse_all(name):          # every paired CI on F1/AUROC/ECE/Brier excludes 0 in ours' favour
        d = J["paired_vs_ours"][name]
        return all(d[x]["ci95"][0] > 0 for x in ("f1_hallucinated", "auroc")) and all(d[x]["ci95"][1] < 0 for x in ("ece", "brier"))
    m("NPrompted", len(prompted))
    m("NPromptedWorseAll", sum(worse_all(f"{k} [logit]") for k in prompted))
    m("NPromptedWorseAllVerbal", sum(worse_all(f"{k} [verbal]") for k in prompted))
    m("NLogitRanksBetter", sum(rows[f"{k} [logit]"]["overall"]["auroc"] > rows[f"{k} [verbal]"]["overall"]["auroc"] for k in prompted))
    m("NVerbalCalBetter", sum(rows[f"{k} [verbal]"]["overall"]["ece"] < rows[f"{k} [logit]"]["overall"]["ece"] for k in prompted))
    m("NPromptedChance", sum(rows[f"{k} [logit]"]["ci95"]["auroc"][0] <= 0.5 for k in prompted))
    m("MiniCheckBPlatt", f"{rows['minicheck-7b [logit]']['platt']['overall']['brier']:.3f}")
    m("OursBPlatt", f"{rows['ours (8-seed mean)']['platt']['overall']['brier']:.3f}")
    # sub-3B prompted models (by executed params): how one-sided their thresholded answers are, and their ranking
    small = [k for k in prompted if J["extra"][k]["params_b"] < 3]
    oneway = [max(rows[f"{k} [logit]"]["overall"]["pred_pos_rate"], 1 - rows[f"{k} [logit]"]["overall"]["pred_pos_rate"]) for k in small]
    bacc = [rows[f"{k} [logit]"]["overall"]["balanced_accuracy"] for k in small]
    m("NSmall", len(small))
    m("SmallOneWayMin", f"{100 * min(oneway):.0f}"); m("SmallOneWayMax", f"{100 * max(oneway):.0f}")
    m("SmallBaccMin", f"{min(bacc):.2f}"); m("SmallBaccMax", f"{max(bacc):.2f}")
    m("NSmallChance", sum(rows[f"{k} [logit]"]["ci95"]["auroc"][0] <= 0.5 for k in small))
    for k, mk in (("bitnet-2b4t", "BitnetPrompted"), ("qwen2.5-1.5b", "QwenSmall")):
        o = rows[f"{k} [logit]"]["overall"]
        m(f"{mk}PosPct", f"{100 * o['pred_pos_rate']:.0f}")
        m(f"{mk}Bacc", f"{o['balanced_accuracy']:.2f}")
    m("MiniCheckPosPct", f"{100 * rows['minicheck-7b [logit]']['overall']['pred_pos_rate']:.0f}")
    m("BasePct", f"{100 * J['n_hallucinated'] / J['n']:.0f}")
    m("BestPromptedA", f"{max(rows[f'{k} [logit]']['overall']['auroc'] for k in prompted):.3f}")
    m("MiniCheckParams", f"{J['extra']['minicheck-7b']['params_b']:.1f}")
    m("MiniCheckOverGpu", f"{lc['minicheck-7b']['usd_per_100k'] / lc['ours GPU']['usd_per_100k']:.1f}")
    if lc["ours CPU"].get("usd_per_100k") is not None:
        m("CpuOverMiniCheck", f"{lc['ours CPU']['usd_per_100k'] / lc['minicheck-7b']['usd_per_100k']:.1f}")
    # exploratory same-body pairs (baselines/ablation_pairs.py -> results/baselines_ablation.json)
    ab = ROOT / "results/baselines_ablation.json"
    if ab.exists():
        AB = json.load(open(ab))["pairs"]
        for arm, mk in (("bitnet", "AbBitnet"), ("qwen", "AbQwen")):
            P = AB[arm]
            for met, sh in BL_METRIC.items():
                m(f"{mk}Dist{sh}", f"{P['distilled']['overall'][met]:.3f}")
                m(f"{mk}Prom{sh}", f"{P['prompted']['overall'][met]:.3f}")
                d = P["diff_distilled_minus_prompted"][met]
                em = lambda v: f"\\ensuremath{{{v:+.3f}}}"  # noqa: E731
                m(f"{mk}D{sh}", em(d["diff"])); m(f"{mk}D{sh}lo", em(d["ci95"][0])); m(f"{mk}D{sh}hi", em(d["ci95"][1]))
            ci = P["prompted"]["ci95"]["auroc"]
            m(f"{mk}PromAlo", f"{ci[0]:.3f}"); m(f"{mk}PromAhi", f"{ci[1]:.3f}")
        rep_ab = AB
    else:
        rep_ab = None
    gpu = lc.get("ours GPU", {}).get("vs_stored_seed6", {})
    if gpu:
        m("GpuReproMed", f"{gpu['median_abs']:.4f}"); m("GpuReproFlips", gpu["verdict_flips"])
    tex.append("\\bottomrule\\end{tabular}")
    (ROOT / "paper/baselines_table.tex").write_text("\n".join(tex) + "\n")
    (ROOT / "paper/baselines_macros.tex").write_text("\n".join(mac) + "\n")
    p = ROOT / "results/paper_stats.json"
    rep = json.load(open(p))
    rep["baselines"] = {"source": "results/baselines_metrics.json", "n": J["n"],
                        "rows": {k: v["overall"] for k, v in rows.items()}, "paired_vs_ours": J["paired_vs_ours"],
                        "ablation_exploratory": rep_ab}
    p.write_text(json.dumps(rep, indent=1, default=float))
    print("wrote paper/baselines_table.tex, paper/baselines_macros.tex, paper_stats.json[baselines]")


def r4_tex():
    """Round-4 full-test / gate headline numbers as \\rf... macros (paper/r4_macros.tex), so prose quoting them is not
    hand-typed. Sources: results/round4_metrics.json, round4_gate.json, round4_metrics_appendix.json,
    heldout_validation_27b.json, paper_stats.json (teacher_rt_test, headline)."""
    m4 = json.load(open(ROOT / "results/round4_metrics.json"))
    t, g = m4["test"], m4["gate"]
    ap = json.load(open(ROOT / "results/round4_metrics_appendix.json"))["arms"]
    ho = json.load(open(ROOT / "results/heldout_validation_27b.json"))["recalibrated"]
    ps = json.load(open(ROOT / "results/paper_stats.json"))
    tp = ps["teacher_rt_test"]["platt"]["overall"]; tr = ps["teacher_rt_test"]["raw"]["overall"]; hd = ps["headline"]
    mac = ["% generated by paper/compute_paper_stats.py baselines (r4_tex) -- do not edit"]
    m = lambda k, v: mac.append(f"\\newcommand{{\\rf{k}}}{{{v}}}")  # noqa: E731
    for arm, mk in (("ternary", "Tern"), ("control", "Peer")):
        for met, sh in (("f1_hallucinated", "F"), ("auroc", "A"), ("ece", "E"), ("brier", "B")):
            m(f"{mk}{sh}", f"{t[arm][met]['mean_over_seeds']:.3f}")
        for task in ("QA", "Summary", "Data2txt"):
            m(f"{mk}F{task.replace('2', 'To')}", f"{t[arm]['per_task_f1_mean'][task]:.3f}")
        m(f"{mk}G", f"{g['arms'][arm]['G']:.4f}")
        m(f"{mk}Glo", f"{g['arms'][arm]['ci95'][0]:.4f}"); m(f"{mk}Ghi", f"{g['arms'][arm]['ci95'][1]:.4f}")
        m(f"{mk}Gate", g["arms"][arm]["result"])
        m(f"{mk}GbAcc", f"{ap[arm]['mean_gb_heldout_accuracy']:.3f}")
    em = lambda v: f"\\ensuremath{{{v:+.3f}}}"  # noqa: E731
    m("DG", em(g["parity"]["dG_tern_minus_ctrl"]))
    m("DGlo", em(g["parity"]["ci95"][0])); m("DGhi", em(g["parity"]["ci95"][1]))
    m("GateThr", f"{g['threshold']:.2f}"); m("NGate", f"{g['n_gate']:,}".replace(",", "{,}"))
    for met, sh in (("f1_hallucinated", "F"), ("auroc", "A"), ("ece", "E"), ("brier", "B")):
        m(f"Teacher{sh}", f"{tp[met]:.3f}")
    for met, sh in (("f1_hallucinated", "F"), ("auroc", "A"), ("ece", "E"), ("brier", "B")):
        d = m4["delta"][met]
        m(f"D{sh}", em(d["tern_minus_ctrl"])); m(f"D{sh}lo", em(d["ci95"][0])); m(f"D{sh}hi", em(d["ci95"][1]))
    for task in ("QA", "Summary", "Data2txt"):
        m(f"TeacherF{task.replace('2', 'To')}", f"{hd['per_task_f1'][task]['teacher_platt']:.3f}")
    m("TeacherRawF", f"{tr['f1_hallucinated']:.3f}"); m("TeacherRawE", f"{tr['ece']:.3f}")
    m("TeacherGbAcc", f"{ho['accuracy']:.3f}")
    m("AurocPctTeacher", f"{100 * hd['auroc_student_over_teacher']:.0f}")
    m("ParamsB", f"{hd['params']['student_executed_total'] / 1e9:.2f}")
    m("ParamsPctTeacher", f"{100 * hd['params']['student_over_teacher']:.1f}")
    r5 = json.load(open(ROOT / "results/round5_ppl_check.json"))
    m("PplUnq", f"{r5['ppl']['unquantized']:,.0f}".replace(",", "{,}"))
    m("PplPacked", f"{r5['ppl_packed_ternary_release_same_text']:.2f}")
    m("PplTernW", f"{r5['ppl']['weights ternary, activations fp32']:.2f}")
    (ROOT / "paper/r4_macros.tex").write_text("\n".join(mac) + "\n")
    print("wrote paper/r4_macros.tex")


def cost_ablation_tex():
    """paper/baselines_cost.tex (deployment table) and paper/baselines_ablation.tex (same body, prompted vs distilled)."""
    J = json.load(open(ROOT / "results/baselines_metrics.json"))
    rows, lc = J["rows"], J["latency_cost"]["rows"]
    t = ["% generated by paper/compute_paper_stats.py baselines -- do not edit",
         "\\begin{tabular}{lllrr}\\toprule",
         "system & params & hardware & latency (s) & \\$ / 100K \\\\\\midrule"]
    ob = f"{json.load(open(ROOT / 'results/paper_stats.json'))['headline']['params']['student_executed_total'] / 1e9:.2f}B"
    spec = [("ours GPU", "ternary judge (ours)", ob, "RTX 4090, batch 1"),
            ("ours CPU", "ternary judge (ours)", ob, "6-core desktop CPU"),
            ("minicheck-7b", "Bespoke-MiniCheck-7B", f"{J['extra']['minicheck-7b']['params_b']:.2f}B", "RTX 4090, batch 1"),
            ("llama3.1-8b", "Llama-3.1-8B-Instruct, prompted", f"{J['extra']['llama3.1-8b']['params_b']:.2f}B", "RTX 4090, batch 1")]
    for k, label, pb, hw in spec:
        v = lc[k]; usd = v.get("usd_per_100k")
        t.append(f"{label} & {pb} & {hw} & {v['latency_median_s']:.3f} & {'--' if usd is None else f'{usd:.2f}'} \\\\")
    t.append("\\bottomrule\\end{tabular}")
    (ROOT / "paper/baselines_cost.tex").write_text("\n".join(t) + "\n")
    AB = json.load(open(ROOT / "results/baselines_ablation.json"))["pairs"]
    a = ["% generated by paper/compute_paper_stats.py baselines -- do not edit (exploratory; baselines/ablation_pairs.py)",
         "\\begin{tabular}{llcccc}\\toprule", "body & regime & F1 & AUROC & ECE & Brier \\\\\\midrule"]
    for arm in ("bitnet", "qwen"):
        P = AB[arm]
        for reg, lab in (("prompted", "prompted (2-shot, logit)"), ("distilled", "distilled (our recipe, 8 seeds)")):
            o, c = P[reg]["overall"], P[reg]["ci95"]
            a.append(f"{P['body'] if reg == 'prompted' else ''} & {lab} & " + " & ".join(
                f"{o[x]:.3f}" for x in ("f1_hallucinated", "auroc", "ece", "brier")) + " \\\\")
        d = P["diff_distilled_minus_prompted"]
        a.append(" & $\\Delta$ (95\\% CI) & " + " & ".join(
            f"${d[x]['diff']:+.3f}$\\ci{{{d[x]['ci95'][0]:+.3f}}}{{{d[x]['ci95'][1]:+.3f}}}" for x in ("f1_hallucinated", "auroc", "ece", "brier"))
            + " \\\\" + ("\\midrule" if arm == "bitnet" else ""))
    a.append("\\bottomrule\\end{tabular}")
    (ROOT / "paper/baselines_ablation.tex").write_text("\n".join(a) + "\n")
    print("wrote paper/baselines_cost.tex, paper/baselines_ablation.tex")


if __name__ == "__main__":
    if sys.argv[1:] == ["baselines"]:
        baselines_tex(); r4_tex(); cost_ablation_tex()
    else:
        main()
