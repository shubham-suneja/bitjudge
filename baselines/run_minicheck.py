#!/usr/bin/env python3
"""Bespoke-MiniCheck-7B via its own package (PROTOCOL.md §5): minicheck @ b58b9fa, vLLM, the package's prompt and
P(supported). Document = the RAGTruth prompt (same input our judge sees); claim = the whole response. At this commit
the package itself splits a multi-sentence claim with nltk.sent_tokenize and returns min over sentences of (max over
document chunks) P(supported) ("SentenceFusion"), with pred_label = 1 iff that score > 0.5. We use it unchanged:
p_halluc = 1 - score; verdict HALLUCINATED iff pred_label == 0.

  python run_minicheck.py <items.jsonl> <out.jsonl> [--limit N] [--max-model-len 32768]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO, REV = "bespokelabs/Bespoke-MiniCheck-7B", "1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8"
HERE = Path(__file__).resolve().parent


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items"); ap.add_argument("out")
    ap.add_argument("--limit", type=int); ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--cache", default="/workspace/bl/hf_minicheck")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    main_sha = HfApi().model_info(REPO).sha
    assert main_sha == REV, f"HF main of {REPO} is {main_sha}, protocol pins {REV} (vLLM downloads main)"
    import nltk
    for res in ("punkt", "punkt_tab"):
        nltk.download(res, quiet=True)
    from minicheck.minicheck import MiniCheck
    scorer = MiniCheck(model_name="Bespoke-MiniCheck-7B", enable_prefix_caching=False, cache_dir=a.cache,
                       max_model_len=a.max_model_len)
    want = json.load(open(HERE / "weights_sha256.json"))["minicheck-7b"]
    snap = next(Path(a.cache).glob(f"models--bespokelabs--Bespoke-MiniCheck-7B/snapshots/{REV}"))
    for f, h in want.items():
        assert sha256(snap / f) == h, f"minicheck weight {f} mismatch"
    items = [json.loads(l) for l in open(a.items)][: a.limit]
    done = {json.loads(l)["pair_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    if not os.path.exists(a.out + ".meta.json"):
        import torch, vllm, minicheck  # noqa: E401
        json.dump({"key": "minicheck-7b", "repo": REPO, "rev": REV, "weights_verified": sorted(want),
                   "max_model_len": scorer.model.max_model_len, "vllm": vllm.__version__, "torch": torch.__version__,
                   "gpu": torch.cuda.get_device_name(0), "minicheck_commit": "b58b9fa69acbd1015ec970fa65dd752413a053d2"},
                  open(a.out + ".meta.json", "w"), indent=1)
    out = open(a.out, "a")
    for r in items:
        if r["pair_id"] in done:
            continue
        n_sent = len(nltk.sent_tokenize(r["response"]))
        t0 = time.perf_counter()
        label, score, _, _ = scorer.score(docs=[r["prompt"]], claims=[r["response"]])
        lat = time.perf_counter() - t0
        p = 1 - float(score[0])
        out.write(json.dumps({"pair_id": r["pair_id"], "p_logit": p, "verdict": "No" if label[0] == 1 else "Yes",
                              "n_sentences": n_sent, "support_score": float(score[0]), "p_verbal": None,
                              "lat_turn1_s": round(lat, 4)}) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
