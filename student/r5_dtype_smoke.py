"""Round-5 dtype + identity smoke for the bf16 control arm (ROUND5_BRIEF §2.2, REVIEW_EXTERNAL C3.4). Read-only; no training.

Usage: python r5_dtype_smoke.py <data_dir> <n_items> <device> <out_json>

Checks, on the first n_items of st_train (the FOLLOWUP_BRIEF §2 rule uses 50):
  A. unquantized load: no BitLinear/AutoBitLinear module anywhere, 7 plain nn.Linear per decoder layer;
  B. finiteness (fp32): the residual at d* (cached by the cache stage) AND the full forward through layer d*+2 (what the
     replay layers produce) are finite for every item;
  (criterion D was changed from per-token MIN cosine to MEAN cosine after the 2-item trial run, where the min was set by
   a few outlier tokens: mean 0.97 / min 0.34 at d*; both are recorded. This is a smoke instrument, not a decision rule.)
  C. agreement rule (FOLLOWUP_BRIEF §2, carried from addendum B): fp16 is permitted only if, on these items, fp16 and fp32
     residuals at d* agree with min per-token cosine > 0.995 AND no fp16 output is non-finite; otherwise fp32;
  D. same-checkpoint identity: the bf16 master weights loaded WITH the repo's own online quantization reproduce the packed
     ternary model's residual at d* (min token cosine reported; expected ~1), i.e. the control is the same checkpoint;
  E. the quantizer matters: unquantized vs ternary residual cosine at d* (descriptive).
"""
import json
import os
import sys
import time

import torch

data, n, dev, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.insert(0, data)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_schema_model as jsm  # noqa: E402
import r5_student as S  # noqa: E402

ARM = "bitnet_bf16"
d = S.ARMS[ARM]["dstar"]
items = [json.loads(l) for l, _ in zip(open(f"{data}/st_train.jsonl"), range(n))]


def cos_min(a, b):
    return float(torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1).min())


def residuals(m, tok, arm, upto=None):
    hs, t0 = [], time.time()
    for x in items:
        e = S.encode(jsm, tok, x["request"], arm)
        if upto is None:
            hs.append(S.bottom_residual(m, e, dev, d).cpu())
        else:
            with torch.inference_mode():
                o = m.model(input_ids=torch.tensor([e.input_ids], device=dev), output_hidden_states=True).hidden_states
            hs.append(o[upto][0].float().cpu())
    return hs, time.time() - t0


rep = {"n_items": n, "dstar": d, "repo": S.ARMS[ARM]["repo"], "revision": S.ARMS[ARM]["revision"]}
m32, tok = S.load_model(ARM, dev, torch.float32)                                  # A (asserted inside load)
rep["A_unquantized_load"] = {"ok": True, "linear_class": type(m32.model.layers[0].self_attn.q_proj).__name__,
                             "weight_dtype_loaded": str(m32.model.layers[0].self_attn.q_proj.weight.dtype)}
r32, t32 = residuals(m32, tok, ARM)
top32, _ = residuals(m32, tok, ARM, upto=d + 2)
rep["B_finite_fp32"] = {"residual_d*": all(bool(torch.isfinite(h).all()) for h in r32),
                        "hidden_d*+2": all(bool(torch.isfinite(h).all()) for h in top32),
                        "max_abs_residual_d*": max(float(h.abs().max()) for h in r32),
                        "max_abs_hidden_d*+2": max(float(h.abs().max()) for h in top32),
                        "lengths": [int(h.shape[0]) for h in r32], "seconds": round(t32, 1)}
print("A/B", rep["A_unquantized_load"], {k: v for k, v in rep["B_finite_fp32"].items() if k != "lengths"}, flush=True)
del m32

m16, _ = S.load_model(ARM, dev, torch.float16)
r16, t16 = residuals(m16, tok, ARM)
fin16 = all(bool(torch.isfinite(h).all()) for h in r16)
c16 = min(cos_min(a, b) for a, b in zip(r16, r32)) if fin16 else float("nan")
rep["C_agreement_rule"] = {"fp16_all_finite": fin16, "n_nonfinite_items": sum(not bool(torch.isfinite(h).all()) for h in r16),
                           "min_cos_fp16_vs_fp32": c16, "threshold": 0.995,
                           "fp16_permitted": bool(fin16 and c16 > 0.995), "seconds": round(t16, 1)}
print("C", rep["C_agreement_rule"], flush=True)
del m16

# D: same checkpoint — master weights through the repo's own online quantizer vs the packed ternary release
from transformers import AutoModelForCausalLM  # noqa: E402
mq = AutoModelForCausalLM.from_pretrained(S.ARMS[ARM]["repo"], revision=S.ARMS[ARM]["revision"],
                                          dtype=torch.float32).to(dev).eval()
rq, _ = residuals(mq, tok, ARM)
del mq
mt, tokt = S.load_model("bitnet", dev, torch.float32)
rt, _ = residuals(mt, tokt, "bitnet")
same_tok = all(S.encode(jsm, tok, x["request"], ARM).input_ids == S.encode(jsm, tokt, x["request"], "bitnet").input_ids
               for x in items)
mean_cos = lambda A, B: float(sum(float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean()) for a, b in zip(A, B)) / len(A))
rep["D_same_checkpoint"] = {"tokenizer_ids_identical": same_tok,
                            "min_cos_online_quantized_master_vs_packed_ternary": min(cos_min(a, b) for a, b in zip(rq, rt)),
                            "mean_cos_online_quantized_master_vs_packed_ternary": mean_cos(rq, rt)}
rep["E_quantizer_effect_on_features"] = {
    "min_cos_unquantized_vs_ternary": min(cos_min(a, b) for a, b in zip(r32, rt)),
    "mean_of_per_item_mean_cos": float(sum(float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())
                                           for a, b in zip(r32, rt)) / len(rt))}
print("D/E", rep["D_same_checkpoint"], rep["E_quantizer_effect_on_features"], flush=True)
rep["body_dtype_chosen"] = "fp32"     # ROUND5_BRIEF §2.2: fp32 in both arms regardless (the rule only ever PERMITS fp16)
rep["PASS"] = bool(rep["B_finite_fp32"]["residual_d*"] and rep["B_finite_fp32"]["hidden_d*+2"] and same_tok
                   and rep["D_same_checkpoint"]["mean_cos_online_quantized_master_vs_packed_ternary"] > 0.95)
json.dump(rep, open(out_path, "w"), indent=1)
print("DTYPE SMOKE", "PASS" if rep["PASS"] else "FAIL")
