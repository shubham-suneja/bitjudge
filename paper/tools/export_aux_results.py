"""Export the paper's auxiliary numbers to results JSONs (ARXIV_READY pass, 2026-11-27).

Before this pass, these numbers were quoted in the paper from write-ups or logs and never written to a results JSON.
Every number here is parsed from a raw file listed in the output's "source" fields; nothing is recomputed from
predictions and no reported value changes.

Usage (from the bitjudge project root, i.e. the release layout):
    python3 paper/tools/export_aux_results.py --root . --out results \
        [--replay-logs replay/bitnet.log replay/qwen.log] [--teacher-count teacher_count.json]
    (teacher_count.json is written by paper/tools/count_teacher_params.py)

Writes:
  latency_native.json      CPU prefill of the full 30-layer body, native kernels (latency/results/rerun_quiet/*.md)
  replay_fidelity.json     implementation gate 1 (student/r3_fidelity.py), re-run on CPU 2026-11-27
  round4_training.json     per-seed plateau epoch, best epoch, evaluation count (vast/runs/r4_*/out/*/train_seed*.json)
  groundbench_summary.json composition, splits and audit of GROUNDBENCH v1 (groundbench/*.jsonl, SPOTCHECK.md)
  r4_data_meta.json        copied from kaggle/r4_dataset/r4_data_meta.json (training-pool and gate-set counts)
  teacher_param_count.json Clef-27B parameter count from its safetensors headers (copied from count_teacher_params.py output)
"""
import argparse
import collections
import json
import re
import shutil
from pathlib import Path

R4_RUNS = ["r4_20261009T135934Z_real_s0-1", "r4_20261009T140439Z_real_s2-3",
           "r4_20261009T140650Z_real_s4-5", "r4_20261009T141341Z_real_s6-7"]   # = round4_metrics_appendix.json "source"
ARMS = {"ternary": "bitnet", "control": "qwen"}


def bench_table(path):
    """llama-bench markdown table -> {test: (tok/s, sd)}, plus the load/timestamp header lines."""
    out, meta = {}, {}
    for line in Path(path).read_text().splitlines():
        if line.startswith(("load_before", "load_after")):
            meta[line.split(":")[0]] = line.split(":", 1)[1].strip()
        elif re.match(r"\d{4}-\d\d-\d\dT", line):
            meta["timestamp"] = line.strip()
        m = re.search(r"\|\s*(pp\d+)\s*\|\s*([\d.]+)\s*±\s*([\d.]+)\s*\|", line)
        if m:
            out[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return out, meta


def latency(root):
    """Headline configurations quoted in the paper (best thread count per engine, quiet-machine re-runs)."""
    cfg = {"bitnetcpp_I2_S": ("rerun_quiet/bitnetcpp-I2_S-t12.md", 12, "bitnet.cpp I2_S (official packed file)"),
           "llamacpp_TQ2_0": ("rerun_quiet/TQ2_0-t12.md", 12, "llama.cpp TQ2_0"),
           "llamacpp_f16": ("rerun_quiet/f16-t6.md", 6, "llama.cpp f16 GGUF of the same ternary values")}
    rows = {}
    for k, (f, th, label) in cfg.items():
        t, meta = bench_table(root / "latency/results" / f)
        tps, sd = t["pp1024"]
        rows[k] = {"engine": label, "threads": th, "pp1024_tok_per_s": tps, "pp1024_tok_per_s_sd": sd,
                   "pp1024_ms": 1024 / tps * 1000, "pp1024_s": 1024 / tps, "all_tests_tok_per_s": t,
                   "source": f"latency/results/{f}", **meta}
    return {
        "what": "CPU prefill of a 1,024-token prompt through the FULL 30-layer BitNet b1.58 2B4T body, batch 1",
        "machine": "AMD Ryzen 5 3600 (6c/12t, AVX2, no AVX-512), 62 GB RAM; see latency/LATENCY.md",
        "command": "llama-bench -m <model> -p 512,1024,2048 -n 0 -t {6,12} -r 5 (mean of 5 after 1 warm-up)",
        "commits": {"llama.cpp": "edd6e2bbdad5930899a93db8fa73c3b61c7b9bcc (+ latency/llama.cpp-local-patch.diff)",
                    "bitnet.cpp": "0b341e582afbf9e1011f24744b554c96a3477eb5"},
        "rows": rows,
        "head_fp32_pytorch_s": {"value": 0.109, "source": "LANEA_RESULT.md ('The head adds 109 ms', section 1; "
                                "'0.11 s', section 6 table); no raw timing log was kept for this measurement"},
        "note": "ms = 1024 / (tok/s) * 1000. The student runs 17 of the 30 layers; a student ported to these kernels "
                "has not been built or fidelity-checked.",
    }


def replay(logs):
    """Parse student/r3_fidelity.py stdout (one log per arm)."""
    out = {"script": "student/r3_fidelity.py (implementation gate 1, FOLLOWUP_R3_BRIEF.md section 4)",
           "criterion": "per-token cosine of replayed hidden_states[d*+2] vs the exact full forward >= 0.99, "
                        "single items and a padded batch, 20 training items, fp32",
           "rerun": "2026-11-27 on CPU (Ryzen 5 3600), torch 2.11.0+cpu, transformers 4.57.6, accelerate 1.16.0, data kaggle/r3_dataset; the original run's "
                    "output survives only as the values quoted in the paper (0.99914 / 0.99919)",
           "arms": {}}
    for p in logs:
        txt = Path(p).read_text()
        m = re.search(r"^(\w+): lengths (\[[^\]]*\]) \| min token cosine single ([\d.]+) \| padded batch ([\d.]+)",
                      txt, re.M)
        g = re.search(r"^GATE1 (PASS|FAIL)", txt, re.M)
        if not (m and g):
            raise SystemExit(f"cannot parse {p}")
        out["arms"][m.group(1)] = {"lengths": json.loads(m.group(2)), "min_cos_single": float(m.group(3)),
                                   "min_cos_padded_batch": float(m.group(4)),
                                   "min_cos": min(float(m.group(3)), float(m.group(4))), "gate": g.group(1),
                                   "log": str(p)}
    return out


def training(root):
    out = {"source_runs": R4_RUNS, "arms": {}}
    for arm, d in ARMS.items():
        per = {}
        for run in R4_RUNS:
            for f in sorted((root / "vast/runs" / run / "out" / d).glob("train_seed*.json")):
                tr = json.loads(f.read_text())
                best = min(tr["history"], key=lambda h: h["val_kl"])
                per[str(tr["seed"])] = {"plateau_epoch": tr["plateau_epoch"], "best_epoch": best["epoch"],
                                        "best_val_kl": best["val_kl"], "evaluations": len(tr["history"]),
                                        "stop_reason": tr["stop_reason"], "file": str(f.relative_to(root))}
        out["arms"][arm] = dict(sorted(per.items(), key=lambda kv: int(kv[0])))
    return out


def groundbench(root):
    gb = [json.loads(l) for l in (root / "groundbench/groundbench.jsonl").open()]
    src = [json.loads(l) for l in (root / "groundbench/sources.jsonl").open()]
    spot = (root / "groundbench/SPOTCHECK.md").read_text()
    m = re.search(r"Agreement:\s*(\d+)\s*/\s*(\d+)", spot)
    split_src = collections.Counter(s["split"] for s in src)
    return {
        "n_cases": len(gb), "n_sources": len(src),
        "by_label": dict(collections.Counter(r["label"] for r in gb)),
        "by_subset": dict(collections.Counter(r["subset"] for r in gb)),
        "cases_by_split": dict(collections.Counter(r["split"] for r in gb)),
        "sources_by_split": dict(split_src),
        "heldout_source_share": split_src["heldout_test"] / len(src),
        "n_transforms": len({r["transform"] for r in gb if r["subset"] == "synthetic"}),
        "blind_audit": {"agree": int(m.group(1)), "n": int(m.group(2)), "source": "groundbench/SPOTCHECK.md"},
        "target_heldout_source_share": 0.60, "source": "groundbench/groundbench.jsonl, sources.jsonl, README.md",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replay-logs", nargs="*", default=[])
    ap.add_argument("--teacher-count", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    w = lambda name, obj: (a.out / name).write_text(json.dumps(obj, indent=1) + "\n")  # noqa: E731
    w("latency_native.json", latency(a.root))
    if a.replay_logs:
        w("replay_fidelity.json", replay(a.replay_logs))
    w("round4_training.json", training(a.root))
    w("groundbench_summary.json", groundbench(a.root))
    shutil.copyfile(a.root / "kaggle/r4_dataset/r4_data_meta.json", a.out / "r4_data_meta.json")
    if a.teacher_count:
        w("teacher_param_count.json", json.loads(a.teacher_count.read_text()))
    print("wrote", sorted(p.name for p in a.out.glob("*.json")))


if __name__ == "__main__":
    main()
