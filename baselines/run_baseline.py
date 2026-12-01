#!/usr/bin/env python3
"""Prompted-LLM baseline runner (baselines/PROTOCOL.md §3–4, §6). One model per invocation, batch 1, greedy.

  python run_baseline.py <model_key> <items.jsonl> <out.jsonl> [--limit N] [--device cuda:0]

Per item: turn 1 -> p_logit = P(Yes)/(P(Yes)+P(No)) from the next-token distribution (verdict = Yes iff p_logit >= .5);
turn 2 (own verdict word appended) -> greedy <= 8 new tokens -> p_verbal. Resumable: items already in out.jsonl are
skipped. Latency = wall-clock of turn 1 (tokenize + forward, CUDA-synchronized); turn 2 is timed separately.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt as P  # noqa: E402

L32_TOK = ("alpindale/Llama-3.2-1B-Instruct", "f92201d8185818a9d079b3b52efdab4b68bdd17f")   # == official 1B/3B tokenizer
MODELS = {   # key: repo, revision, dtype, attention, notes (PROTOCOL.md §3 table)
    "qwen2.5-1.5b": dict(repo="Qwen/Qwen2.5-1.5B-Instruct", rev="989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "llama3.2-1b": dict(repo="alpindale/Llama-3.2-1B-Instruct", rev="f92201d8185818a9d079b3b52efdab4b68bdd17f",
                        llama=True),
    "llama3.2-3b": dict(repo="unsloth/Llama-3.2-3B-Instruct", rev="006f5dcd1393c3add266de40994ba96225e9689d",
                        tok=L32_TOK, llama=True,
                        config_fix={"eos_token_id": [128001, 128008, 128009], "pad_token_id": None}),
    "gemma2-2b": dict(repo="Efficient-Large-Model/gemma-2-2b-it", rev="569d9809d0c8b6722d4d31b5a77a2ec7a400650a",
                      attn="eager"),
    "phi3.5-mini": dict(repo="microsoft/Phi-3.5-mini-instruct", rev="2fe192450127e6a83f7441aef6e3ca586c338b77"),
    "qwen2.5-7b": dict(repo="Qwen/Qwen2.5-7B-Instruct", rev="a09a35458c702b33eeacc393d103063234e8bc28"),
    "llama3.1-8b": dict(repo="NousResearch/Meta-Llama-3.1-8B-Instruct", rev="d10aef7999a2b5ba950ab3974312feeedbfe0b77",
                        template_from=L32_TOK, llama=True),
    "bitnet-2b4t": dict(repo="microsoft/bitnet-b1.58-2B-4T", rev="04c3b9ad9361b824064a1f25ea60a8be9599b127",
                        dtype="fp32"),
}
# official LFS sha256 of every weight shard (from the OFFICIAL repos' metadata, 2026-10-14); checked after download
WEIGHTS = json.load(open(Path(__file__).resolve().parent / "weights_sha256.json"))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load(key, device):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    m = MODELS[key]
    path = snapshot_download(m["repo"], revision=m["rev"], allow_patterns=["*.json", "*.safetensors", "*.model",
                                                                            "*.jinja", "*.txt", "*.py"])
    for f, want in WEIGHTS[key].items():                       # weights must be byte-identical to the official repo
        got = sha256(Path(path) / f)
        assert got == want, f"{key}: {f} sha256 {got} != official {want}"
    tok_path = path if "tok" not in m else snapshot_download(m["tok"][0], revision=m["tok"][1],
                                                             allow_patterns=["tokenizer*", "special_tokens_map.json"])
    tok = AutoTokenizer.from_pretrained(tok_path)
    if "template_from" in m:
        tok.chat_template = AutoTokenizer.from_pretrained(snapshot_download(
            m["template_from"][0], revision=m["template_from"][1], allow_patterns=["tokenizer*", "special_tokens_map.json"])).chat_template
    cfg = AutoConfig.from_pretrained(path)
    for k, v in m.get("config_fix", {}).items():
        setattr(cfg, k, v)
    dtype = torch.float32 if m.get("dtype") == "fp32" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(path, config=cfg, dtype=dtype,
                                                 attn_implementation=m.get("attn", "sdpa")).to(device).eval()
    return tok, model, {"path": path, "dtype": str(dtype), "weights_verified": sorted(WEIGHTS[key])}


def first_ids(tok, words):
    """First NON-WHITESPACE token of each variant (amendment A6: SentencePiece tokenizers such as Phi-3.5's encode
    " Yes" as ['▁', '▁Yes']; the bare '▁' piece carries no Yes/No information and is shared with " No")."""
    ids = set()
    for w in words:
        for i in tok(w, add_special_tokens=False)["input_ids"]:
            if tok.decode([i]).strip() and tok.convert_ids_to_tokens(i).strip("▁Ġ "):
                ids.add(i)
                break
    return sorted(ids)


def render(tok, msgs, llama):
    kw = {"date_string": P.LLAMA_DATE} if llama else {}
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)


def encode(tok, text, device):
    """Tokenize the rendered chat like each model's own usage (tokenizer(prompt) with default special tokens), but never
    add a second BOS when the template already starts with it (Llama-3.x, Gemma-2). Amendment A1 (PROTOCOL.md §12)."""
    add = not (tok.bos_token and text.startswith(tok.bos_token))
    return tok(text, add_special_tokens=add, return_tensors="pt")["input_ids"].to(device)


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key"); ap.add_argument("items"); ap.add_argument("out")
    ap.add_argument("--limit", type=int); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    m = MODELS[a.key]
    tok, model, info = load(a.key, a.device)
    yes, no = first_ids(tok, P.YES), first_ids(tok, P.NO)
    assert yes and no and not set(yes) & set(no), (yes, no)
    items = [json.loads(l) for l in open(a.items)][: a.limit]
    done = {json.loads(l)["pair_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    meta_path = a.out + ".meta.json"
    if not os.path.exists(meta_path):
        r0 = items[0]
        json.dump({"key": a.key, **m, **info, "yes_ids": yes, "no_ids": no,
                   "yes_tokens": tok.convert_ids_to_tokens(yes), "no_tokens": tok.convert_ids_to_tokens(no),
                   "torch": torch.__version__, "transformers": __import__("transformers").__version__,
                   "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "cpu",
                   "first_tokens_turn2_item0": tok.convert_ids_to_tokens(encode(tok, render(
                       tok, P.turn2(r0["prompt"], r0["response"], "Yes"), m.get("llama")), "cpu")[0, :4].tolist()),
                   "rendered_turn2_item0": render(tok, P.turn2(r0["prompt"], r0["response"], "Yes"), m.get("llama"))},
                  open(meta_path, "w"), indent=1)
    out = open(a.out, "a")
    for r in items:
        if r["pair_id"] in done:
            continue
        sync(a.device); t0 = time.perf_counter()
        ids = encode(tok, render(tok, P.turn1(r["prompt"], r["response"]), m.get("llama")), a.device)
        logits = model(input_ids=ids).logits[0, -1].float()
        pr = torch.softmax(logits, -1)
        py, pn = float(pr[yes].sum()), float(pr[no].sum())
        sync(a.device); lat1 = time.perf_counter() - t0
        p_logit = py / (py + pn) if py + pn > 0 else 0.5
        verdict = "Yes" if p_logit >= 0.5 else "No"
        top1 = tok.convert_ids_to_tokens(int(pr.argmax()))
        t1 = time.perf_counter()
        ids2 = encode(tok, render(tok, P.turn2(r["prompt"], r["response"], verdict), m.get("llama")), a.device)
        gen = model.generate(input_ids=ids2, attention_mask=torch.ones_like(ids2), max_new_tokens=8, do_sample=False,
                             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        sync(a.device); lat2 = time.perf_counter() - t1
        txt = tok.decode(gen[0, ids2.shape[1]:], skip_special_tokens=True)
        out.write(json.dumps({"pair_id": r["pair_id"], "p_logit": p_logit, "mass_yes_no": py + pn, "top1": top1,
                              "verdict": verdict, "verbal_raw": txt, "p_verbal": P.parse_confidence(txt),
                              "tokens_turn1": int(ids.shape[1]), "lat_turn1_s": round(lat1, 4),
                              "lat_turn2_s": round(lat2, 4)}) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
