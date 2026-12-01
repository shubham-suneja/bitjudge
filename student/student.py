"""Lane A student: FROZEN BitNet b1.58 2B4T body + Clef-style joint schema head, distilled from the recalibrated
Clef-27B teacher. Runs on CPU (smoke tests) and on Kaggle T4 (real runs). See PHASE3_PREREG.md §4.

Pipeline:
  encode(pair)      -> SystemOne request (identical schema to the teacher) -> jsm.encode_record with BitNet tokenizer
  cache_hidden(...) -> one frozen-body forward per example; final hidden states saved as fp16 .npy shards
  train_head(...)   -> KL(teacher_T || student_T) * T^2 on cached features; T in {1,2,3,4}
  predict(...)      -> per-question probabilities for evaluation
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BITNET = "microsoft/bitnet-b1.58-2B-4T"
HEAD_CFG = {"hidden_size": 2560, "width": 1024, "routing_layers": 2, "layers": 4, "heads": 16, "feedforward": 4096}
MAX_LEN = 4096  # BitNet context


def load_body(device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BITNET)
    m = AutoModelForCausalLM.from_pretrained(BITNET, dtype=dtype).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    emb = m.get_input_embeddings().weight  # tied with lm_head (tie_word_embeddings=true)
    return m, tok, emb


def encode(jsm, tok, req):
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc = jsm.encode_record(tok, req, max_length=MAX_LEN)
    return enc, pad


@torch.inference_mode()
def body_hidden(model, enc, device, fp32_model=None):
    """Final (post-norm) hidden states for one encoded record. Falls back to an fp32 body on non-finite output."""
    ids = torch.tensor([enc.input_ids], device=device)
    h = model.model(input_ids=ids).last_hidden_state[0]
    fallback = False
    if not torch.isfinite(h).all():
        if fp32_model is None:  # caller handles it (flags the item for an fp32 recompute)
            return h.to(torch.float16).cpu().numpy(), True
        h = fp32_model.model(input_ids=ids.to(next(fp32_model.parameters()).device)).last_hidden_state[0].to(device)
        fallback = True
    return h.to(torch.float16).cpu().numpy(), fallback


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


class Rows:  # head indexes embedding rows; keep the fp16 table on device, return fp32 rows
    def __init__(self, W):
        self.W = W

    def __getitem__(self, idx):
        return self.W[idx.to(self.W.device)].float()


def make_head(jsm, device, seed=0):
    torch.manual_seed(seed)
    return jsm.JointSchemaHead(**HEAD_CFG).to(device, torch.float32)


def head_logits(jsm, head, rows, metas, hiddens, device):
    """Run the head on a mini-batch of cached examples. Returns list (per example) of list (per question) logits."""
    L = max(len(m["input_ids"]) for m in metas)
    H = torch.zeros(len(metas), L, HEAD_CFG["hidden_size"], device=device)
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
    """Teacher probabilities at temperature T: p^(1/T) renormalised (== softmax(log p / T))."""
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1) ** (1.0 / T)
    return q / q.sum()


def kd_loss(logits_list, targets_list, T):
    """Sum over questions of KL(teacher_T || student_T) * T^2, averaged over examples."""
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


def train_head(jsm, rows, data, val, device, T, epochs=3, lr=2e-4, batch=8, seed=0, log=print, hard_stop=None):
    """data/val: lists of (meta, hidden, targets) where targets = per-question prob vectors (option order = meta)."""
    head = make_head(jsm, device, seed)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(data) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.06)
    rng = np.random.default_rng(seed)
    best = (float("inf"), None)
    n_steps = 0
    for ep in range(epochs):
        head.train()
        order = rng.permutation(len(data))
        t0, run = time.time(), 0.0
        for b in range(0, len(order), batch):
            if hard_stop and time.time() > hard_stop:
                log("hard stop inside training"); break
            ix = order[b:b + batch]
            metas = [data[i][0] for i in ix]
            out = head_logits(jsm, head, rows, metas, [data[i][1] for i in ix], device)
            loss = kd_loss(out, [data[i][2] for i in ix], T)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss.detach())
            n_steps += 1
        if n_steps == 0:  # budget hit before any update: never let an untrained head be selected
            log(f"T={T}: no training steps taken"); break
        vl = evaluate_kd(jsm, head, rows, val, device, T=1.0)
        log(f"T={T} epoch {ep + 1}/{epochs} train_kd={run / max(1, len(order) // batch):.4f} val_kd(T=1)={vl:.4f} "
            f"({time.time() - t0:.0f}s)")
        if vl < best[0]:
            best = (vl, {k: v.detach().clone() for k, v in head.state_dict().items()})
    if best[1] is None:
        return head, float("inf")
    head.load_state_dict(best[1])
    log(f"T={T}: {n_steps} optimiser steps")
    return head, best[0]


@torch.inference_mode()
def evaluate_kd(jsm, head, rows, data, device, T=1.0, batch=8):
    head.eval()
    tot, n = 0.0, 0
    for b in range(0, len(data), batch):
        chunk = data[b:b + batch]
        out = head_logits(jsm, head, rows, [c[0] for c in chunk], [c[1] for c in chunk], device)
        tot += float(kd_loss(out, [c[2] for c in chunk], T)) * len(chunk)
        n += len(chunk)
    return tot / max(n, 1)


@torch.inference_mode()
def predict(jsm, head, rows, data, device, batch=8):
    """-> list of {question_id: {option_id: p}} for each (meta, hidden, *) item."""
    head.eval()
    res = []
    for b in range(0, len(data), batch):
        chunk = data[b:b + batch]
        out = head_logits(jsm, head, rows, [c[0] for c in chunk], [c[1] for c in chunk], device)
        for meta, qlogits in zip([c[0] for c in chunk], out):
            res.append({q["question_id"]: dict(zip(q["option_ids"], F.softmax(lg.float(), -1).tolist()))
                        for q, lg in zip(meta["questions"], qlogits)})
    return res


def targets_from_teacher(meta, teacher_probs):
    """Align teacher {question_id: {option: p}} to the student's option order for each question (None if absent)."""
    out = []
    for q in meta["questions"]:
        tp = teacher_probs.get(q["question_id"])
        out.append(None if tp is None else [tp[o] for o in q["option_ids"]])
    return out
