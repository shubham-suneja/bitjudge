#!/usr/bin/env python3
"""Our judge (round-4 ternary, seed 6 = demo checkpoint) on the rented GPU, batch 1, for the latency/cost columns
(PROTOCOL.md §6). Same code path as r4_run.py predict (student/r3_student.py, fp32 body, fp8 residual round trip) and
the same torch/transformers versions as the round-4 eval. Its probabilities are logged as a GPU reproduction check of
the stored eval predictions; the comparison-table metrics still come from the stored predictions (PROTOCOL.md §6).

  python run_ours_gpu.py <code_dir> <data_dir> <best_seed6.pt> <items.jsonl> <out.jsonl> [--limit N]
"""
import argparse
import json
import os
import sys
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    for k in ("code", "data", "ckpt", "items", "out"):
        ap.add_argument(k)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    sys.path[:0] = [a.code, a.data]
    import joint_schema_model as jsm
    import r3_student as S
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda:0"
    tok = AutoTokenizer.from_pretrained(S.ARMS["bitnet"]["repo"], revision="04c3b9ad9361b824064a1f25ea60a8be9599b127")
    m = AutoModelForCausalLM.from_pretrained(S.ARMS["bitnet"]["repo"], revision="04c3b9ad9361b824064a1f25ea60a8be9599b127",
                                             dtype=torch.float32).to(dev).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    top = S.Top(m, 15, lora=True).to(dev)        # LoRA wrappers are created on CPU (as in r4_run._load_top_and_rows) — A4
    rows = S.Rows(m.get_input_embeddings().weight.detach().to(torch.float16))
    head = S.make_head(jsm, top.config.hidden_size, dev, 6)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    head.load_state_dict(ck["head"]); top.load_state_dict(ck["top"], strict=False)
    top.eval(); head.eval()
    req = {json.loads(l)["pair_id"]: json.loads(l)["request"] for l in open(os.path.join(a.data, "st_eval_rt.jsonl"))}
    items = [json.loads(l) for l in open(a.items)][: a.limit]
    done = {json.loads(l)["pair_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    out = open(a.out, "a")
    for r in items:
        if r["pair_id"] in done:
            continue
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.inference_mode():
            enc = S.encode(jsm, tok, req[r["pair_id"]], "bitnet")
            h = S.bottom_residual(m, enc, dev, 15)
            s = torch.sqrt((h * h).mean(-1, keepdim=True) + 1e-6)
            h = (h / s).to(torch.float8_e4m3fn).float() * s
            meta = S.records_meta(enc)
            n = len(meta["input_ids"])
            mask = torch.ones(1, n, dtype=torch.long, device=dev)
            lg = head(top(h.unsqueeze(0), mask).float(), torch.tensor([meta["input_ids"]], device=dev), mask,
                      [S.meta_to_record(jsm, meta)], rows)
            q = meta["questions"][0]
            p = float(torch.softmax(lg[0][0].float(), -1)[q["option_ids"].index("true")])
        torch.cuda.synchronize(); lat = time.perf_counter() - t0
        out.write(json.dumps({"pair_id": r["pair_id"], "p_logit": p, "verdict": "Yes" if p >= 0.5 else "No",
                              "p_verbal": None, "tokens_turn1": n, "lat_turn1_s": round(lat, 4)}) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
