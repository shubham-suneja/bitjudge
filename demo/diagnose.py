#!/usr/bin/env python3
"""Why does the CLI miss the recorded seed-6 probabilities by up to 0.03 (VERIFY.txt)? Measures, on the same 10 items:
  A. CPU self-noise: the same model and input with a different thread count (only changes fp accumulation order)
  B. effect of the fp8 residual round trip (eval cache) on/off
  C. the eval's exact micro-batch (r4_run predicted rt in pairs, micro=2, right-padded): replay that pairing
  D. identity discrimination: |CLI - recorded seed s| for all 8 recorded ternary seeds (is the CLI closest to seed 6?)
Writes demo/DIAGNOSE.txt."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import judge_cli as C  # noqa: E402

ids = [l.split()[0] for l in open(HERE / "VERIFY.txt") if l.startswith("rt-test-")]
cli12 = {l.split()[0]: float(l.split()[5]) for l in open(HERE / "VERIFY.txt") if l.startswith("rt-test-")}
rows = [json.loads(l) for l in open(C.DATA / "st_eval_rt.jsonl")]
idx = {r["pair_id"]: k for k, r in enumerate(rows)}
REC = {}
for f in sorted((C.ROOT / "vast/runs").glob("r4_*_real_s*/out/bitnet/seed*/student_rt.jsonl")):
    REC[int(f.parent.name[4:])] = {json.loads(l)["pair_id"]: json.loads(l)["probs"]["q"]["true"] for l in open(f)}

out = []
w = lambda s="": (out.append(s), print(s, flush=True))  # noqa: E731

J = C.Judge(threads=5)
torch, S, jsm = J.torch, J.S, J.jsm


def residual(req, fp8=True):
    enc = S.encode(jsm, J.tok, req, C.ARM)
    with torch.inference_mode():
        h = S.bottom_residual(J.model, enc, "cpu", J.dstar)
    if fp8:
        s = torch.sqrt((h * h).mean(-1, keepdim=True) + 1e-6)
        h = (h / s).to(torch.float8_e4m3fn).float() * s
    return S.records_meta(enc), h


def pair_batch(k):
    """eval micro-batch containing row k: rows (2j, 2j+1) of st_eval_rt.jsonl, padded to the longer one."""
    a = k - (k % 2)
    mates = [m for m in (a, a + 1) if m < len(rows)]
    metas, Hs = zip(*[residual(rows[m]["request"]) for m in mates])
    L = max(len(m["input_ids"]) for m in metas)
    H = torch.zeros(len(mates), L, Hs[0].shape[-1])
    ids = torch.zeros(len(mates), L, dtype=torch.long)
    mask = torch.zeros(len(mates), L, dtype=torch.long)
    for i, (m, h) in enumerate(zip(metas, Hs)):
        n = len(m["input_ids"])
        H[i, :n], ids[i, :n], mask[i, :n] = h, torch.tensor(m["input_ids"]), 1
    with torch.inference_mode():
        lg = J.head(J.top(H, mask).float(), ids, mask, [S.meta_to_record(jsm, m) for m in metas], J.rows)
    return float(torch.softmax(lg[mates.index(k)][0].float(), -1)[metas[0]["questions"][0]["option_ids"].index("true")])


def batch1(req, fp8=True):
    meta, h = residual(req, fp8)
    n = len(meta["input_ids"])
    with torch.inference_mode():
        lg = J.head(J.top(h.unsqueeze(0), torch.ones(1, n, dtype=torch.long)).float(), torch.tensor([meta["input_ids"]]),
                    torch.ones(1, n, dtype=torch.long), [S.meta_to_record(jsm, meta)], J.rows)
    return float(torch.softmax(lg[0][0].float(), -1)[meta["questions"][0]["option_ids"].index("true")])


w("bitjudge demo — diagnosis of the VERIFY.txt probability gap (same 10 RAGTruth-test items)")
w("rec6 = recorded seed-6 eval (GPU); cli12 = CLI, 12 threads (VERIFY.txt); cli5 = CLI, 5 threads; nofp8 = 5 threads "
  "without the fp8 round trip; pair = 5 threads, eval micro-batch pairing replayed")
w()
w(f"{'pair_id':14s} {'rec6':>8s} {'cli12':>8s} {'cli5':>8s} {'nofp8':>8s} {'pair':>8s} | {'|12-5|':>7s} {'|fp8|':>7s} "
  f"{'|pair-5|':>8s} {'|cli-rec6|':>10s}")
A, B, Cc, G = [], [], [], []
for i in ids:
    req = rows[idx[i]]["request"]
    p5, pn, pp = batch1(req), batch1(req, fp8=False), pair_batch(idx[i])
    A.append(abs(cli12[i] - p5)); B.append(abs(p5 - pn)); Cc.append(abs(pp - p5)); G.append(abs(cli12[i] - REC[6][i]))
    w(f"{i:14s} {REC[6][i]:8.4f} {cli12[i]:8.4f} {p5:8.4f} {pn:8.4f} {pp:8.4f} | {A[-1]:7.4f} {B[-1]:7.4f} {Cc[-1]:8.4f} "
      f"{G[-1]:10.4f}")
w()
w(f"A  CPU self-noise (12 vs 5 threads, same machine, same everything): max {max(A):.4f} mean {np.mean(A):.4f}")
w(f"B  fp8 round trip on vs off:                                      max {max(B):.4f} mean {np.mean(B):.4f}")
w(f"C  eval micro-batch pairing vs batch 1:                            max {max(Cc):.4f} mean {np.mean(Cc):.4f}")
w(f"   CLI (12 thr) vs recorded GPU seed 6:                            max {max(G):.4f} mean {np.mean(G):.4f}")
w()
w("D  identity: mean / max |CLI(12 thr) - recorded seed s| over the 10 items, and seed-6-vs-seed-s on all 2,700 test items")
for s in sorted(REC):
    d = [abs(cli12[i] - REC[s][i]) for i in ids]
    allp = np.array([abs(REC[6][k] - REC[s][k]) for k in REC[6]])
    w(f"   seed {s}: CLI mean {np.mean(d):.4f} max {max(d):.4f} | rec6 vs rec{s} on 2,700: mean {allp.mean():.4f} "
      f"p95 {np.percentile(allp, 95):.4f}")
(HERE / "DIAGNOSE.txt").write_text("\n".join(out) + "\n")
