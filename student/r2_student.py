"""Round 2 (FOLLOWUP_BRIEF.md): body-agnostic frozen-body + Clef joint head distillation with multi-depth features.

Bodies: ternary arm = microsoft/bitnet-b1.58-2B-4T (fp32 activations), control arm = Qwen/Qwen2.5-1.5B-Instruct.
Features: hidden_states[k] = output of layer k (hidden_states[-1] == post-norm last_hidden_state, verified for both
bodies with transformers 5.18). Each cached depth is stored PER-TOKEN RMS-NORMALISED in fp16: the head's first op is a
per-token LayerNorm (scale-invariant), so this is lossless for the head and avoids fp16 overflow of BitNet's residual
stream (mean per-token norm ~1e5 at mid depth).
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

BODIES = {
    "bitnet": {"repo": "microsoft/bitnet-b1.58-2B-4T", "depths": [15, 23, 30], "max_len": 4096},
    "qwen": {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "depths": [14, 21, 28], "max_len": 16384},
}
HEAD_BASE = {"width": 1024, "routing_layers": 2, "layers": 4, "heads": 16, "feedforward": 4096}


def load_body(arm, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    repo = BODIES[arm]["repo"]
    tok = AutoTokenizer.from_pretrained(repo)
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    assert m.config.num_hidden_layers == max(BODIES[arm]["depths"]), "final depth must equal num_hidden_layers"
    return m, tok


def embeddings(arm, device):
    """fp16 input-embedding table (tied with the LM head for both bodies) for the head's lexical option vectors."""
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(BODIES[arm]["repo"], dtype=torch.float32)
    W = m.get_input_embeddings().weight.detach().to(torch.float16).to(device)
    hidden = m.config.hidden_size
    del m
    return W, hidden


def pad_id(tok):
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def encode(jsm, tok, req, arm):
    return jsm.encode_record(tok, req, max_length=BODIES[arm]["max_len"])


def rmsnorm_np(h):
    h = h.astype(np.float32)
    return (h / np.sqrt((h * h).mean(-1, keepdims=True) + 1e-6)).astype(np.float16)


@torch.inference_mode()
def depth_features(model, enc, device, depths):
    """-> ({depth: fp16 [L, H] per-token RMS-normalised}, nonfinite_flag)."""
    ids = torch.tensor([enc.input_ids], device=device)
    out = model.model(input_ids=ids, output_hidden_states=True)
    feats, bad = {}, False
    for d in depths:
        h = out.hidden_states[d][0].float()
        if not torch.isfinite(h).all():
            bad = True
        h = h / torch.sqrt((h * h).mean(-1, keepdim=True) + 1e-6)
        feats[d] = h.to(torch.float16).cpu().numpy()
    return feats, bad


def save_feat(path, h16):
    """Store a per-token RMS-normalised feature map as float8 e4m3 (bytes as uint8). Fidelity measured on round-2 smoke
    caches: min token cosine >= 0.9991, mean relative error 2.6%, max |x| ~31 (e4m3 range 448). Halves disk vs fp16 —
    required by Kaggle's temp-disk quota (round-2 launch 1: control killed at ~95 GB)."""
    t = torch.from_numpy(np.asarray(h16, dtype=np.float32)).to(torch.float8_e4m3fn)
    np.save(path, t.view(torch.uint8).numpy())


def load_feat(path, dtype=np.float32):
    u = np.load(path)
    return torch.from_numpy(u).view(torch.float8_e4m3fn).to(torch.float32).numpy().astype(dtype, copy=False)


def records_meta(enc):
    return {"input_ids": list(enc.input_ids), "record_id": enc.record_id,
            "questions": [{"question_id": q.question_id, "question_type": q.question_type,
                           "question_span": list(q.question_span), "option_spans": [list(s) for s in q.option_spans],
                           "option_ids": list(q.option_ids)} for q in enc.questions]}


def meta_to_record(jsm, meta):
    qs = tuple(jsm.EncodedQuestion(question_id=q["question_id"], question_type=q["question_type"],
                                   question_span=tuple(q["question_span"]),
                                   option_spans=tuple(tuple(s) for s in q["option_spans"]),
                                   option_ids=tuple(q["option_ids"])) for q in meta["questions"])
    return jsm.EncodedRecord(input_ids=tuple(meta["input_ids"]), questions=qs, record_id=meta["record_id"])


class Rows:
    def __init__(self, W):
        self.W = W

    def __getitem__(self, idx):
        return self.W[idx.to(self.W.device)].float()


def make_head(jsm, hidden, device, seed=0):
    torch.manual_seed(seed)
    return jsm.JointSchemaHead(hidden_size=hidden, **HEAD_BASE).to(device, torch.float32)


def head_logits(jsm, head, rows, metas, hiddens, device, hidden):
    L = max(len(m["input_ids"]) for m in metas)
    H = torch.zeros(len(metas), L, hidden, device=device)
    ids = torch.zeros(len(metas), L, dtype=torch.long, device=device)
    mask = torch.zeros(len(metas), L, dtype=torch.long, device=device)
    recs = []
    for i, (m, h) in enumerate(zip(metas, hiddens)):
        n = len(m["input_ids"])
        H[i, :n] = torch.from_numpy(np.asarray(h, dtype=np.float32)).to(device)
        ids[i, :n] = torch.tensor(m["input_ids"], device=device)
        mask[i, :n] = 1
        recs.append(meta_to_record(jsm, m))
    return head(H, ids, mask, recs, rows)


def soften(p, T):
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1) ** (1.0 / T)
    return q / q.sum()


def kd_loss(logits_list, targets_list, T):
    tot, n = 0.0, 0
    for qlogits, qtargets in zip(logits_list, targets_list):
        for lg, tgt in zip(qlogits, qtargets):
            if tgt is None:
                continue
            t = torch.tensor(soften(tgt, T), dtype=torch.float32, device=lg.device)
            logq = F.log_softmax(lg.float() / T, dim=-1)
            tot = tot + (T * T) * torch.sum(t * (torch.log(t) - logq))
            n += 1
    return tot / max(n, 1)


@torch.inference_mode()
def eval_kd(jsm, head, rows, data, device, hidden, batch=8):
    head.eval()
    tot, n = 0.0, 0
    for b in range(0, len(data), batch):
        ch = data[b:b + batch]
        out = head_logits(jsm, head, rows, [c[0] for c in ch], [c[1] for c in ch], device, hidden)
        tot += float(kd_loss(out, [c[2] for c in ch], 1.0)) * len(ch)
        n += len(ch)
    return tot / max(n, 1)


def train(jsm, rows, data, val, device, hidden, T, max_epochs, patience, lr=2e-4, batch=8, seed=0, warmup=0.06,
          log=print, deadline=None):
    """Cosine schedule (6% warm-up) over max_epochs; early stopping on val KL (T=1) with `patience`; returns the
    best-epoch head, its val KL and the per-epoch history. Zero optimiser steps -> val KL = inf (never selected)."""
    head = make_head(jsm, hidden, device, seed)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(data) / batch)
    total = max(1, max_epochs * steps_per_epoch)
    warm = max(1, int(warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    rng = np.random.default_rng(seed)
    best, hist, bad_epochs, n_steps = (float("inf"), None, -1), [], 0, 0
    for ep in range(max_epochs):
        head.train()
        order = rng.permutation(len(data))
        t0, run, k = time.time(), 0.0, 0
        stopped = False
        for b in range(0, len(order), batch):
            if deadline and time.time() > deadline:
                stopped = True
                break
            ix = order[b:b + batch]
            out = head_logits(jsm, head, rows, [data[i][0] for i in ix], [data[i][1] for i in ix], device, hidden)
            loss = kd_loss(out, [data[i][2] for i in ix], T)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss.detach())
            k += 1
            n_steps += 1
        if k == 0:
            log(f"T={T} epoch {ep + 1}: no steps (deadline)")
            break
        vl = eval_kd(jsm, head, rows, val, device, hidden)
        hist.append({"epoch": ep + 1, "train_kd": run / k, "val_kl": vl, "steps": k, "sec": round(time.time() - t0, 1),
                     "partial": stopped})
        log(f"T={T} epoch {ep + 1}/{max_epochs} train_kd={run / k:.4f} val_kl={vl:.4f} steps={k} ({time.time() - t0:.0f}s)")
        if vl < best[0]:
            best, bad_epochs = (vl, {kk: v.detach().cpu().clone() for kk, v in head.state_dict().items()}, ep + 1), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log(f"T={T}: early stop after epoch {ep + 1}")
                break
        if stopped:
            break
    if best[1] is None:
        return head, float("inf"), hist, n_steps, None
    head.load_state_dict(best[1])
    return head, best[0], hist, n_steps, best[2]


@torch.inference_mode()
def predict(jsm, head, rows, data, device, hidden, batch=8):
    head.eval()
    res = []
    for b in range(0, len(data), batch):
        ch = data[b:b + batch]
        out = head_logits(jsm, head, rows, [c[0] for c in ch], [c[1] for c in ch], device, hidden)
        for meta, ql in zip([c[0] for c in ch], out):
            res.append({q["question_id"]: dict(zip(q["option_ids"], F.softmax(lg.float(), -1).tolist()))
                        for q, lg in zip(meta["questions"], ql)})
    return res


def targets_from_teacher(meta, teacher_probs):
    out = []
    for q in meta["questions"]:
        tp = teacher_probs.get(q["question_id"])
        out.append(None if tp is None else [tp[o] for o in q["option_ids"]])
    return out
