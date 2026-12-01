#!/usr/bin/env python3
"""bitjudge — CPU inference CLI for the round-4 ternary grounding judge (seed 6).

The model is the one that was evaluated, not a reconstruction of it. This file imports the round-4 code
(student/r3_student.py plus the Clef joint_schema_model.py in kaggle/r4_dataset) and runs the same path that
r4_run.py used on the eval sets:
  BitNet b1.58 2B4T (packed ternary, fp32 activations) layers 1..15
    -> per-token RMS-normalised fp8 e4m3 round trip (this is how the eval cache stored the residual)
    -> layers 16, 17 with LoRA (best_seed6.pt) -> Clef joint head -> P(true) for the one RAGTruth noul question.
P(true) is P(the response contains content not supported by the source), so it is P(hallucinated). The verdict
threshold is 0.5, the paper's operating point (ragtruth/score_rt.py). No recalibration is applied.

Usage:
  judge_cli.py --source doc.txt --response answer.txt          # each value is a file path or literal text
  judge_cli.py --source doc.txt --response -                   # '-' reads that field from stdin
  judge_cli.py --batch pairs.jsonl [--out preds.jsonl]         # rows: {"source","response"[,"task"][,"id"]}
                                                               #   or {"request": <Clef request>[,"pair_id"]}
  cat pairs.jsonl | judge_cli.py --batch -
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "kaggle/r4_dataset"
CKPT = ROOT / "vast/runs/r4_20261009T141341Z_real_s6-7/out/bitnet/best_seed6.pt"
SEED, ARM, THRESHOLD = 6, "bitnet", 0.5
REVISION = "04c3b9ad9361b824064a1f25ea60a8be9599b127"     # HF snapshot cached on this box

sys.path.insert(0, str(DATA))
sys.path.insert(0, str(ROOT / "student"))
sys.path.insert(0, str(ROOT / "ragtruth"))


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def text_arg(v, stdin_cache):
    if v == "-":
        if "v" not in stdin_cache:
            stdin_cache["v"] = sys.stdin.read()
        return stdin_cache["v"]
    if len(v) < 4096 and "\n" not in v and os.path.isfile(v):
        return Path(v).read_text()
    return v


def make_request(source, response, task=None):
    from di_adapter import build_request          # the exact RAGTruth request builder used for every eval set
    prompt = f"{task.rstrip()}\n{source}" if task else source
    return build_request({"prompt": prompt, "response": response})


class Judge:
    def __init__(self, ckpt=CKPT, threads=None, fp8=True):
        import torch
        import joint_schema_model as jsm
        import r3_student as S
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(threads or os.cpu_count())
        self.torch, self.jsm, self.S, self.fp8 = torch, jsm, S, fp8
        t0 = time.time()
        repo = S.ARMS[ARM]["repo"]
        self.tok = AutoTokenizer.from_pretrained(repo, revision=REVISION)
        m = AutoModelForCausalLM.from_pretrained(repo, revision=REVISION, dtype=torch.float32).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.dstar = S.ARMS[ARM]["dstar"]
        # LoRA wraps layers d*+1, d*+2 in place; the bottom pass stops after layer d*, so it never touches them
        self.top = S.Top(m, self.dstar, lora=True)
        self.rows = S.Rows(m.get_input_embeddings().weight.detach().to(torch.float16))   # as r4_run._load_top_and_rows
        self.head = S.make_head(jsm, self.top.config.hidden_size, "cpu", SEED)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.head.load_state_dict(ck["head"])
        missing, unexpected = self.top.load_state_dict(ck["top"], strict=False)
        assert not unexpected and all(".A." not in k and ".B." not in k for k in missing), "adapter keys mismatch"
        self.ckpt_info = {"path": str(ckpt), "best_epoch": ck["epoch"], "val_kl": ck["val_kl"]}
        self.model = m
        self.top.eval(); self.head.eval()
        self.load_s = time.time() - t0

    def __call__(self, request):
        torch, S, jsm = self.torch, self.S, self.jsm
        t0 = time.time()
        with torch.inference_mode():
            enc = S.encode(jsm, self.tok, request, ARM)
            h = S.bottom_residual(self.model, enc, "cpu", self.dstar)
            if self.fp8:                                          # identical to save_cache -> load_cache
                s = torch.sqrt((h * h).mean(-1, keepdim=True) + 1e-6)
                h = (h / s).to(torch.float8_e4m3fn).float() * s
            meta = S.records_meta(enc)
            n = len(meta["input_ids"])
            ids = torch.tensor([meta["input_ids"]])
            mask = torch.ones(1, n, dtype=torch.long)
            out = self.top(h.unsqueeze(0), mask)
            logits = self.head(out.float(), ids, mask, [S.meta_to_record(jsm, meta)], self.rows)
        q = meta["questions"][0]
        probs = dict(zip(q["option_ids"], torch.softmax(logits[0][0].float(), -1).tolist()))
        p = probs["true"]
        return {"p_hallucinated": p, "verdict": "HALLUCINATED" if p >= THRESHOLD else "SUPPORTED",
                "threshold": THRESHOLD, "tokens": n, "latency_s": round(time.time() - t0, 3)}


def main():
    ap = argparse.ArgumentParser(description="Ternary (BitNet b1.58 2B4T) RAGTruth-style hallucination judge, CPU.")
    ap.add_argument("--source", help="source/context: file path, literal text, or '-' for stdin")
    ap.add_argument("--response", help="response to judge: file path, literal text, or '-' for stdin")
    ap.add_argument("--task", help="optional task line put before the source, e.g. 'Summarize the following news:'")
    ap.add_argument("--batch", help="JSONL file of pairs (or '-' for stdin)")
    ap.add_argument("--out", help="batch mode: write JSONL results here (default stdout)")
    ap.add_argument("--json", action="store_true", help="single mode: print the result as JSON")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--no-fp8", action="store_true", help="skip the fp8 residual round trip the eval cache used")
    ap.add_argument("--ckpt", default=str(CKPT))
    a = ap.parse_args()
    if not a.batch and not (a.source and a.response):
        if not sys.stdin.isatty():
            a.batch = "-"
        else:
            ap.error("give --source and --response, or --batch")
    if a.source == "-" and a.response == "-":
        ap.error("only one of --source/--response can come from stdin")

    log("loading BitNet b1.58 2B4T + seed-6 adapter/head (CPU, fp32 activations)...")
    J = Judge(Path(a.ckpt), a.threads, fp8=not a.no_fp8)
    log(f"loaded in {J.load_s:.1f}s; checkpoint epoch {J.ckpt_info['best_epoch']} val KL {J.ckpt_info['val_kl']:.4f}")

    if a.batch:
        src = sys.stdin if a.batch == "-" else open(a.batch)
        out = open(a.out, "w") if a.out else sys.stdout
        for k, line in enumerate(src):
            if not line.strip():
                continue
            r = json.loads(line)
            req = r["request"] if "request" in r else make_request(r["source"], r["response"], r.get("task"))
            res = J(req)
            res = {"id": r.get("id", r.get("pair_id", k)), **res}
            out.write(json.dumps(res) + "\n"); out.flush()
            log(f"[{res['id']}] p={res['p_hallucinated']:.4f} {res['verdict']} ({res['tokens']} tok, {res['latency_s']:.2f}s)")
        return

    cache = {}
    res = J(make_request(text_arg(a.source, cache), text_arg(a.response, cache), a.task))
    if a.json:
        print(json.dumps(res))
    else:
        print(f"P(hallucinated) = {res['p_hallucinated']:.4f}")
        print(f"verdict         = {res['verdict']}  (threshold {THRESHOLD})")
        print(f"latency         = {res['latency_s']:.2f} s  ({res['tokens']} tokens, excludes {J.load_s:.0f}s model load)")


if __name__ == "__main__":
    main()
