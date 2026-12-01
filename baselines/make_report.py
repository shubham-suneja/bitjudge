#!/usr/bin/env python3
"""results/baselines_metrics.json -> baselines/BASELINES_REPORT.md tables (PROTOCOL.md §10). Numbers only from the JSON.
The "where baselines beat our judge" list is computed mechanically (rule §10.2), never hand-picked.
Prose that interprets results lives in BASELINES_REPORT.md between the generated blocks and is written by hand."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
J = json.load(open(ROOT / "results/baselines_metrics.json"))
OURS = "ours (8-seed mean)"
LOWER_BETTER = {"ece", "brier"}
NAMES = {"qwen2.5-1.5b": "Qwen2.5-1.5B-Instruct", "llama3.2-1b": "Llama-3.2-1B-Instruct", "gemma2-2b": "Gemma-2-2b-it",
         "llama3.2-3b": "Llama-3.2-3B-Instruct", "phi3.5-mini": "Phi-3.5-mini-instruct",
         "bitnet-2b4t": "BitNet b1.58 2B4T, prompted", "qwen2.5-7b": "Qwen2.5-7B-Instruct",
         "llama3.1-8b": "Llama-3.1-8B-Instruct", "minicheck-7b": "Bespoke-MiniCheck-7B (own usage)"}


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def key_of(row):
    return row.split(" [")[0]


def main_table():
    L = ["| model | params | F1 | AUROC | ECE | Brier | F1 95% CI | AUROC 95% CI |", "|---|---|---|---|---|---|---|---|"]
    for name, r in J["rows"].items():
        if name.endswith("[verbal]"):
            continue
        o = r["overall"]; k = key_of(name)
        p = J["extra"].get(k, {}).get("params_b")
        label = NAMES.get(k, name) + (" — logit" if name.endswith("[logit]") and k != "minicheck-7b" else "")
        if name == OURS:
            label = "**ternary judge (ours), 8-seed mean**"; p = 1.62
        if name.startswith("ours seed"):
            p = 1.62
        if name.startswith("teacher"):
            p = 27.4
        L.append(f"| {label} | {'' if p is None else f'{p:.2f}B'} | {f3(o['f1_hallucinated'])} | {f3(o['auroc'])} | "
                 f"{f3(o['ece'])} | {f3(o['brier'])} | {ci(r['ci95']['f1_hallucinated'])} | {ci(r['ci95']['auroc'])} |")
    return "\n".join(L)


def wins():
    out = []
    for name, d in J["paired_vs_ours"].items():
        for m, v in d.items():
            better = v["diff"] > 0 if m in LOWER_BETTER else v["diff"] < 0     # diff = ours - baseline
            if better:
                clear = (v["ci95"][0] > 0) if m in LOWER_BETTER else (v["ci95"][1] < 0)
                out.append(f"- **{NAMES.get(key_of(name), name)}{' (verbal)' if name.endswith('[verbal]') else ''}** "
                           f"beats ours on **{m}**: ours − baseline = {v['diff']:+.3f}, 95% CI {ci(v['ci95'])} → "
                           f"{'**clearly better**' if clear else 'better on the point estimate, CI overlaps'}")
    return "\n".join(out) if out else "- None: no baseline beats our judge's point estimate on F1, AUROC, ECE or Brier."


def paired():
    L = ["| baseline | ΔF1 (ours − b) | ΔAUROC | ΔECE | ΔBrier |", "|---|---|---|---|---|"]
    for name, d in J["paired_vs_ours"].items():
        cells = [f"{d[m]['diff']:+.3f} {ci(d[m]['ci95'])}" for m in ("f1_hallucinated", "auroc", "ece", "brier")]
        L.append(f"| {NAMES.get(key_of(name), name)} [{name.split('[')[1]} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def per_task():
    tasks = sorted(next(iter(J["rows"].values()))["per_task"])
    L = ["| model | " + " | ".join(f"{t} F1 | {t} AUROC" for t in tasks) + " |", "|---|" + "---|" * (2 * len(tasks))]
    for name, r in J["rows"].items():
        if name.endswith("[verbal]"):
            continue
        L.append(f"| {NAMES.get(key_of(name), name)} | " + " | ".join(
            f"{f3(r['per_task'][t]['f1_hallucinated'])} | {f3(r['per_task'][t]['auroc'])}" for t in tasks) + " |")
    return "\n".join(L)


def calib():
    L = ["| model | ECE logit | ECE verbal | AUROC logit | AUROC verbal | verbal parse fail | distinct verbal values | "
         "median P(Yes)+P(No) | argmax not Yes/No |", "|---|---|---|---|---|---|---|---|---|"]
    for k, ex in J["extra"].items():
        if k == "minicheck-7b":
            continue
        lo, vb = J["rows"][f"{k} [logit]"]["overall"], J["rows"][f"{k} [verbal]"]["overall"]
        L.append(f"| {NAMES[k]} | {f3(lo['ece'])} | {f3(vb['ece'])} | {f3(lo['auroc'])} | {f3(vb['auroc'])} | "
                 f"{ex['verbal_parse_fail']:.1%} | {ex['verbal_distinct_values']} | {ex['mass_yes_no_median']:.3f} | "
                 f"{ex['top1_not_yes_no']:.1%} |")
    return "\n".join(L)


def platt():
    L = ["| model | ECE raw → Platt | F1 raw → Platt | Brier raw → Platt |", "|---|---|---|---|"]
    for name, r in J["rows"].items():
        if "platt" not in r:
            continue
        o, p = r["overall"], r["platt"]["overall"]
        L.append(f"| {NAMES.get(key_of(name), name)}{' [' + name.split('[')[1] if '[' in name else ''} | "
                 f"{f3(o['ece'])} → {f3(p['ece'])} | {f3(o['f1_hallucinated'])} → {f3(p['f1_hallucinated'])} | "
                 f"{f3(o['brier'])} → {f3(p['brier'])} |")
    return "\n".join(L)


def cost():
    lc = J["latency_cost"]["rows"]
    L = ["| system | hardware | median latency / judgment | $ per 100K judgments | compute-h per 100K |", "|---|---|---|---|---|"]
    for k, v in lc.items():
        usd = v.get("usd_per_100k")
        L.append(f"| {NAMES.get(k, k)} | {v['hardware']} | {v['latency_median_s']:.3f} s | "
                 f"{'—' if usd is None else f'${usd:.2f}'} | {v['latency_median_s'] * 1e5 / 3600:.1f} |")
    return "\n".join(L)


BLOCKS = {"MAIN": main_table, "WINS": wins, "PAIRED": paired, "TASK": per_task, "CALIB": calib, "PLATT": platt,
          "COST": cost}

if __name__ == "__main__":
    path = ROOT / "baselines/BASELINES_REPORT.md"
    text = path.read_text()
    for k, fn in BLOCKS.items():
        text = re.sub(rf"(<!-- GEN:{k} -->).*?(<!-- /GEN:{k} -->)", lambda m: m.group(1) + "\n" + fn() + "\n" + m.group(2),
                      text, flags=re.S)
    path.write_text(text)
    print("report tables regenerated from results/baselines_metrics.json")
