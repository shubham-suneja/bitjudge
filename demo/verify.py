#!/usr/bin/env python3
"""Sanity gate: the CLI must reproduce the recorded round-4 seed-6 RAGTruth-test predictions.

Picks 10 RAGTruth test pairs (seeded; 5 gold-hallucinated + 5 gold-clean, stratified by task where possible), feeds
their exact eval requests (kaggle/r4_dataset/st_eval_rt.jsonl) through judge_cli.Judge, and compares P(true) with
vast/runs/.../out/bitnet/seed6/student_rt.jsonl (computed on an RTX 4090 on 2026-10-09). Writes demo/VERIFY.txt.
"""
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import judge_cli as C  # noqa: E402
import score_rt as RT  # noqa: E402

TOL = 1e-3          # declared before running; abs diff in P(true)
N, RNG_SEED = 10, 20261014

rec = {json.loads(l)["pair_id"]: json.loads(l)["probs"]["q"]["true"]
       for l in open(C.CKPT.parent / f"seed{C.SEED}/student_rt.jsonl")}
reqs = {json.loads(l)["pair_id"]: json.loads(l)["request"] for l in open(C.DATA / "st_eval_rt.jsonl")}
G = RT.gold()
rng = random.Random(RNG_SEED)
pick = []
for y in (1, 0):
    pool = sorted(i for i in rec if G[i]["y"] == y)
    rng.shuffle(pool)
    by_task = {}
    for i in pool:
        by_task.setdefault(G[i]["task"], []).append(i)
    tasks = sorted(by_task)
    k = 0
    while sum(1 for i in pick if G[i]["y"] == y) < N // 2:
        t = tasks[k % len(tasks)]
        if by_task[t]:
            pick.append(by_task[t].pop(0))
        k += 1

sha = hashlib.sha256(open(C.CKPT, "rb").read()).hexdigest()
J = C.Judge()
lines = []
w = lambda s="": (lines.append(s), print(s, flush=True))  # noqa: E731
w("bitjudge demo — sanity gate: CLI vs recorded round-4 eval predictions (ternary arm, seed 6)")
w(f"run at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} on {platform.processor() or platform.machine()}, "
  f"{C.os.cpu_count()} threads, torch {J.torch.__version__}")
w(f"checkpoint  {C.CKPT.relative_to(C.ROOT)}  sha256 {sha}")
w(f"            best epoch {J.ckpt_info['best_epoch']}, val KL {J.ckpt_info['val_kl']:.6f} (selection rule: best val KL)")
w(f"body        microsoft/bitnet-b1.58-2B-4T @ {C.REVISION}, packed ternary, fp32 activations (eval: body_dtype fp32)")
w(f"recorded    {(C.CKPT.parent / 'seed6/student_rt.jsonl').relative_to(C.ROOT)} (RTX 4090, torch 2.6.0+cu124, "
  f"transformers 5.18.0)")
w(f"inputs      exact eval requests from kaggle/r4_dataset/st_eval_rt.jsonl; sample seed {RNG_SEED}")
w(f"tolerance   |p_cli - p_recorded| <= {TOL} (declared before the run)")
w()
w(f"{'pair_id':14s} {'task':10s} {'gold':>4s} {'tok':>5s} {'p_recorded':>11s} {'p_cli':>11s} {'abs diff':>10s} "
  f"{'verdict match':>13s} {'latency':>8s}")
diffs, ok_all, lat = [], True, []
for i in pick:
    r = J(reqs[i])
    d = abs(r["p_hallucinated"] - rec[i])
    same = (r["p_hallucinated"] >= 0.5) == (rec[i] >= 0.5)
    ok_all &= d <= TOL and same
    diffs.append(d); lat.append((r["tokens"], r["latency_s"]))
    w(f"{i:14s} {G[i]['task']:10s} {G[i]['y']:>4d} {r['tokens']:>5d} {rec[i]:>11.6f} {r['p_hallucinated']:>11.6f} "
      f"{d:>10.2e} {str(same):>13s} {r['latency_s']:>7.2f}s")
w()
w(f"max abs diff {max(diffs):.2e}, mean {sum(diffs) / len(diffs):.2e}; verdicts identical {sum(1 for _ in diffs)}"
  f"/{len(diffs)}" if ok_all else f"max abs diff {max(diffs):.2e}")
w(f"RESULT: {'PASS' if ok_all else 'FAIL'} — the CLI {'reproduces' if ok_all else 'does NOT reproduce'} the evaluated "
  f"model's recorded predictions within {TOL}.")
(HERE / "VERIFY.txt").write_text("\n".join(lines) + "\n")
sys.exit(0 if ok_all else 1)
