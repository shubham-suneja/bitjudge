"""All paper figures, from results/*.json only (PAPER_PLAN §5). Run from bitjudge/:
    paper/.venv/bin/python paper/figures/make_figures.py
Palette validated with the dataviz validator (light, adjacent): ternary blue #2a78d6, control orange #eb6834,
aqua #1baf7a; reference/teacher in neutral ink. Every arm also differs by marker/linestyle (grayscale-safe).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
R = lambda f: json.load(open(ROOT / "results" / f))  # noqa: E731
TERN, CTRL, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df"
ARM = {"ternary": dict(c=TERN, m="o", label="ternary student (BitNet b1.58 2B4T)"),
       "control": dict(c=CTRL, m="s", label="fp peer student (Qwen2.5-1.5B)")}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "lines.linewidth": 1.5, "savefig.bbox": "tight", "pdf.fonttype": 42})
W1, W2 = 3.3, 6.8          # single-column / full-width inches


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def f1_ppl():
    d = R("round5_ppl_check.json")
    p = d["ppl"]
    rows = [("packed ternary\nrelease", d["ppl_packed_ternary_release_same_text"], TERN),
            ("master, online\nquantizer", d["ppl_master_online_quant"], TERN),
            ("master, ternary W\nfp32 activations", p["weights ternary, activations fp32"], TERN),
            ("master, fp W\nint8 activations", p["weights fp, int8 activations only"], MUTED),
            ("master,\nunquantized", p["unquantized"], MUTED)]
    fig, ax = plt.subplots(figsize=(W2 * 0.62, 2.0))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.55, hatch=[None, None, None, "//", "//"],
            edgecolor="white", linewidth=0.5)
    for yi, r in zip(y, rows):
        ax.text(r[1] * 1.15, yi, (f"{r[1]:,.2f}" if r[1] < 100 else f"{r[1]:,.0f}"), va="center", color=INK, fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(10, 2e5)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("perplexity (log scale; same 1,024 tokens)")
    ax.grid(axis="y", visible=False)
    save(fig, "f1_ppl_collapse")


def f2_f3_geometry():
    g = R("round5_weight_geometry.json")
    rd = np.array([m["rel_dist"] for m in g["matrices"]])
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    ax.hist(rd, bins=np.arange(0.60, 0.96, 0.0125), color=MUTED, edgecolor="white", linewidth=0.6)
    ax.axvline(rd.mean(), color=INK, lw=1, ls="--")
    ax.text(rd.mean() + 0.005, ax.get_ylim()[1] * 0.9, f"mean {rd.mean():.3f}", fontsize=7, color=INK)
    ax.set_xlabel(r"$\|W - \mathrm{tern}(W)\|\,/\,\|W\|$ per projection matrix")
    ax.set_ylabel(f"matrices (of {len(rd)})")
    save(fig, "f2_latent_distance")

    L = g["layer_cosines"]
    k = [x["hidden_state"] for x in L]
    fig, ax = plt.subplots(figsize=(W1, 2.0))
    ax.plot(k, [x["cos_online_quantized_master_vs_ternary"] for x in L], color=TERN, marker="o", ms=3,
            label="master through its ternarizer")
    ax.plot(k, [x["cos_unquantized_vs_ternary"] for x in L], color=MUTED, marker="^", ms=3, ls="--",
            label="master unquantized")
    ax.axvline(15, color=GRID, lw=3, zorder=0)
    ax.text(15.5, 0.86, r"$d^*=15$", fontsize=7, color=MUTED)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("hidden state index (0 = embeddings)")
    ax.set_ylabel("mean token cosine vs packed release")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "f3_layer_cosine")


def f4_gates():
    s, g4 = R("paper_stats.json"), R("round4_gate.json")
    r1 = s["round1_val_gate"]["round1_ternary"]
    pts = [("R1\nfrozen, final layer", "ternary", r1["auroc"], r1["ci95"])]
    for rnd, lab in (("round2", "R2\nfrozen, mid layer"), ("round3_run2_seed0", "R3\nLoRA, seed 0")):
        for a in ("ternary", "control"):
            v = s["gate_cis_r2_r3"][rnd][a]
            pts.append((lab, a, v["auroc"], v["ci95"]))
    for a in ("ternary", "control"):
        v = g4["arms"][a]
        pts.append(("R4\nLoRA, 8 seeds", a, v["G"], v["ci95"]))
    labs = list(dict.fromkeys(p[0] for p in pts))
    fig, ax = plt.subplots(figsize=(W2 * 0.62, 2.3))
    for lab, a, v, (lo, hi) in pts:
        x = labs.index(lab) + (-0.12 if a == "ternary" else 0.12)
        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt=ARM[a]["m"], color=ARM[a]["c"], ms=5, capsize=2, lw=1.2,
                    mec="white", mew=0.6)
    ax.axhline(0.85, color=INK, lw=0.8, ls=":")
    ax.text(0.55, 0.853, "gate 0.85", fontsize=7, color=INK, ha="center", va="bottom")
    ax.set_xticks(range(len(labs)), labs)
    ax.set_ylabel("gate AUROC (95% CI)")
    ax.text(0.01, 0.98, "R1–R3: RAGTruth val, n = 300\nR4: held-out gate set, n = 2,974", transform=ax.transAxes,
            fontsize=6.5, color=MUTED, va="top")
    ax.set_ylim(0.62, 0.93)
    for a in ARM:
        ax.plot([], [], ARM[a]["m"], color=ARM[a]["c"], label=ARM[a]["label"])
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", visible=False)
    save(fig, "f4_gates_across_rounds")


def f5_seeds():
    g4, s = R("round4_gate.json"), R("paper_stats.json")
    ece = s["round4_extra"]["per_seed_test_ece"]
    fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.75, 1.9))
    rng = np.random.default_rng(0)
    for i, a in enumerate(("ternary", "control")):
        au = np.array(list(g4["arms"][a]["per_seed_auroc"].values()))
        ec = np.array(list(ece[a].values()))
        for ax, vals in ((axs[0], au), (axs[1], ec)):
            ax.scatter(i + rng.uniform(-0.08, 0.08, len(vals)), vals, color=ARM[a]["c"], marker=ARM[a]["m"], s=22,
                       edgecolor="white", linewidth=0.6, zorder=3)
            ax.plot([i - 0.22, i + 0.22], [vals.mean()] * 2, color=INK, lw=1.2)
    axs[0].axhline(0.85, color=INK, lw=0.8, ls=":")
    axs[0].set_ylabel("gate AUROC (n = 2,974)")
    axs[1].set_ylabel("RAGTruth test ECE (15 bins)")
    for ax in axs:
        ax.set_xticks([0, 1], ["ternary", "fp peer"])
        ax.set_xlim(-0.5, 1.5)
        ax.grid(axis="x", visible=False)
    axs[0].set_title("per-seed capability (8 seeds/arm)", color=INK)
    axs[1].set_title("per-seed calibration", color=INK)
    fig.tight_layout(w_pad=2)
    save(fig, "f5_seed_spread")


def f6_reliability():
    rel = R("paper_stats.json")["reliability_r4"]
    fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.75, 2.5), sharey=True)
    tp = [(b["mean_p"], b["frac_pos"]) for b in rel["teacher_platt"] if b["n"] >= 10]
    for ax, a in zip(axs, ("ternary", "control")):
        ax.plot([0, 1], [0, 1], color=GRID, lw=1.5, zorder=0)
        ax.plot(*zip(*tp), color=INK, lw=1, ls="--", label="teacher + Platt")
        for sd, bins in rel["arms"][a].items():
            xy = [(b["mean_p"], b["frac_pos"]) for b in bins if b["n"] >= 10]
            ax.plot(*zip(*xy), color=ARM[a]["c"], lw=0.8, alpha=0.55, marker=ARM[a]["m"], ms=1.8)
        ax.plot([], [], color=ARM[a]["c"], marker=ARM[a]["m"], ms=3, label=f"{a if a == 'ternary' else 'fp peer'}: 8 seeds")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("predicted P(hallucinated)")
        ax.legend(frameon=False, loc="upper left")
    axs[0].set_ylabel("observed fraction hallucinated")
    fig.text(0.5, -0.02, "RAGTruth test (2,700); 15 equal-width bins, bins with n < 10 omitted", ha="center", fontsize=6.5, color=MUTED)
    fig.tight_layout(w_pad=1.5)
    save(fig, "f6_reliability")


if __name__ == "__main__":
    f1_ppl(); f2_f3_geometry(); f4_gates(); f5_seeds(); f6_reliability()
