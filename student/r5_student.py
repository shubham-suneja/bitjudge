"""Round 5 (ROUND5_BRIEF.md) = r3_student.py (rounds 3-4) + ONE added arm, "bitnet_bf16": the bf16 MASTER weights of
the same BitNet b1.58 2B4T checkpoint, loaded with the repo's quantization_config REMOVED, so every linear is a plain
nn.Linear and the forward pass is unquantized (the repo ships quantization_mode "online", which would re-ternarize on
the fly). The "bitnet" and "qwen" arms are byte-for-byte the round-3/4 code paths.

Round 3 (FOLLOWUP_R3_BRIEF.md): frozen bottom (layers 1..d*) -> cached raw residual -> LoRA on layers d*+1, d*+2
(trainable adapters only) -> Clef joint head. Same code for both arms; runs on CPU (smoke) and CUDA (vast.ai 4090).

Cache format per item: <k>.f8.npy (uint8 view of float8_e4m3fn, per-token RMS-normalised residual) +
<k>.scale.npy (float32 per-token RMS). raw = f8 * scale (the decoder layers are NOT scale-invariant).
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARMS = {
    "bitnet": {"repo": "microsoft/bitnet-b1.58-2B-4T", "dstar": 15, "max_len": 4096},
    "qwen": {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "dstar": 21, "max_len": 16384},
    # round 5 control: same checkpoint, bf16 master weights, unquantized forward; d* = 15 reused (ROUND5_BRIEF §2.4)
    "bitnet_bf16": {"repo": "microsoft/bitnet-b1.58-2B-4T-bf16", "revision": "276681394656abdadb8e80e5b2c3db5e5d7fcaff",
                    "dstar": 15, "max_len": 4096, "unquantized": True},
}
LORA = {"r": 16, "alpha": 32, "dropout": 0.05,
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
HEAD_BASE = {"width": 1024, "routing_layers": 2, "layers": 4, "heads": 16, "feedforward": 4096}


# ------------------------------------------------------------------ bodies -------------------------------------------
def load_model(arm, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    repo = ARMS[arm]["repo"]
    if ARMS[arm].get("unquantized"):
        return _load_unquantized(arm, device, dtype)
    tok = AutoTokenizer.from_pretrained(repo)
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, tok


def _load_unquantized(arm, device, dtype):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    a = ARMS[arm]
    cfg = AutoConfig.from_pretrained(a["repo"], revision=a["revision"])
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    tok = AutoTokenizer.from_pretrained(a["repo"], revision=a["revision"])
    m = AutoModelForCausalLM.from_pretrained(a["repo"], revision=a["revision"], config=cfg, dtype=dtype).to(device).eval()
    assert_unquantized(m)
    for p in m.parameters():
        p.requires_grad_(False)
    return m, tok


def assert_unquantized(m):
    """Every projection in every decoder layer must be a plain nn.Linear (no BitLinear/AutoBitLinear anywhere)."""
    bad = [f"{n}:{type(x).__name__}" for n, x in m.named_modules() if "bitlinear" in type(x).__name__.lower()]
    assert not bad, f"quantized modules present in the unquantized arm: {bad[:5]}"
    n_lin = sum(isinstance(x, nn.Linear) for x in m.model.layers.modules())
    assert n_lin == 7 * len(m.model.layers), f"expected 7 nn.Linear per layer, found {n_lin}"


def encode(jsm, tok, req, arm):
    return jsm.encode_record(tok, req, max_length=ARMS[arm]["max_len"])


@torch.inference_mode()
def bottom_residual(model, enc, device, dstar):
    """Raw output of decoder layer d* (== hidden_states[d*], the residual ENTERING layer d*+1). Runs layers 1..d* only
    (hook + early exit), so the cost is d*/L of a full forward."""
    captured = {}

    class _Stop(Exception):
        pass

    def hook(mod, inp, out):
        captured["h"] = (out[0] if isinstance(out, tuple) else out).detach()
        raise _Stop()

    h = model.model.layers[dstar - 1].register_forward_hook(hook)
    try:
        model.model(input_ids=torch.tensor([enc.input_ids], device=device))
    except _Stop:
        pass
    finally:
        h.remove()
    return captured["h"][0].float()


def save_cache(prefix, h):
    s = torch.sqrt((h * h).mean(-1, keepdim=True) + 1e-6)
    q = (h / s).to(torch.float8_e4m3fn)
    np.save(f"{prefix}.f8.npy", q.view(torch.uint8).cpu().numpy())
    np.save(f"{prefix}.scale.npy", s.squeeze(-1).cpu().numpy().astype(np.float32))
    return int(q.numel() + s.numel() * 4)


def load_cache(prefix):
    q = torch.from_numpy(np.load(f"{prefix}.f8.npy")).view(torch.float8_e4m3fn).float()
    s = torch.from_numpy(np.load(f"{prefix}.scale.npy")).float().unsqueeze(-1)
    return q * s


# ------------------------------------------------------------------ LoRA + replay ------------------------------------
class LoRAWrap(nn.Module):
    """y = base(x) + (alpha/r) * B(A(dropout(x))); base frozen (packed ternary AutoBitLinear on BitNet). A ~ kaiming,
    B = 0 -> identical to the base at init (checked by the replay-fidelity gate)."""

    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        din, dout = base.in_features, base.out_features
        self.A = nn.Linear(din, r, bias=False)
        self.B = nn.Linear(r, dout, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.base(x)
        return y + self.scale * self.B(self.A(self.drop(x.to(self.A.weight.dtype)))).to(y.dtype)


def attach_lora(layer, cfg=LORA):
    n = 0
    for name, mod in list(layer.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in cfg["targets"] and not isinstance(child, LoRAWrap) and hasattr(child, "in_features"):
                setattr(mod, child_name, LoRAWrap(child, cfg["r"], cfg["alpha"], cfg["dropout"]))
                n += 1
    return n


class Top(nn.Module):
    """Layers d*+1, d*+2 of the body, replayed from the cached residual."""

    def __init__(self, model, dstar, lora=True):
        super().__init__()
        self.layers = nn.ModuleList([model.model.layers[dstar], model.model.layers[dstar + 1]])
        self.rotary = model.model.rotary_emb
        self.n_wrapped = sum(attach_lora(l) for l in self.layers) if lora else 0
        self.config = model.config

    def forward(self, h, attn_mask):
        B, L, _ = h.shape
        pos = torch.arange(L, device=h.device).unsqueeze(0).expand(B, L)
        cos, sin = self.rotary(h, pos)
        causal = torch.ones(L, L, device=h.device, dtype=torch.bool).tril()
        allowed = causal.unsqueeze(0) & attn_mask.bool().unsqueeze(1)          # [B, L(query), L(key)]
        mask = torch.zeros(B, 1, L, L, device=h.device, dtype=h.dtype)
        mask = mask.masked_fill(~allowed.unsqueeze(1), torch.finfo(h.dtype).min)
        for layer in self.layers:
            out = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=(cos, sin))
            h = out[0] if isinstance(out, tuple) else out
        return h

    def adapter_params(self):
        return [p for n, p in self.named_parameters() if ".A." in n or ".B." in n]


def freeze_all_but_adapters(top):
    for n, p in top.named_parameters():
        p.requires_grad_(".A." in n or ".B." in n)


def fingerprint(top):
    """Checksum of the FROZEN base weights (excludes adapters) — must not change during training."""
    tot = 0.0
    for n, t in list(top.named_parameters()) + list(top.named_buffers()):
        if ".A." in n or ".B." in n:
            continue
        if t.dtype.is_floating_point:
            tot += float(t.detach().double().abs().sum())
        else:
            tot += float(t.detach().double().sum())
    return tot


# ------------------------------------------------------------------ head + batching ----------------------------------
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


def make_head(jsm, hidden, device, seed):
    torch.manual_seed(seed)
    return jsm.JointSchemaHead(hidden_size=hidden, **HEAD_BASE).to(device, torch.float32)


def forward_batch(jsm, top, head, rows, metas, prefixes, device):
    L = max(len(m["input_ids"]) for m in metas)
    hidden = top.config.hidden_size
    H = torch.zeros(len(metas), L, hidden, device=device)
    ids = torch.zeros(len(metas), L, dtype=torch.long, device=device)
    mask = torch.zeros(len(metas), L, dtype=torch.long, device=device)
    for i, (m, p) in enumerate(zip(metas, prefixes)):
        n = len(m["input_ids"])
        H[i, :n] = load_cache(p).to(device)
        ids[i, :n] = torch.tensor(m["input_ids"], device=device)
        mask[i, :n] = 1
    out = top(H, mask)
    return head(out.float(), ids, mask, [meta_to_record(jsm, m) for m in metas], rows)


def kd_loss(logits_list, targets_list, T=1.0):
    tot, n = 0.0, 0
    for qlogits, qtargets in zip(logits_list, targets_list):
        for lg, tgt in zip(qlogits, qtargets):
            if tgt is None:
                continue
            t = torch.tensor(np.clip(tgt, 1e-12, 1) / np.clip(tgt, 1e-12, 1).sum(), dtype=torch.float32, device=lg.device)
            logq = F.log_softmax(lg.float() / T, dim=-1)
            tot = tot + (T * T) * torch.sum(t * (torch.log(t) - logq))
            n += 1
    return tot / max(n, 1)


def targets_from_teacher(meta, teacher_probs):
    out = []
    for q in meta["questions"]:
        tp = teacher_probs.get(q["question_id"])
        out.append(None if tp is None else [tp[o] for o in q["option_ids"]])
    return out
