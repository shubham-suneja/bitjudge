"""Round-5 descriptive geometry for the paper (PAPER_PLAN F2/F3), CPU fp32, read-only. Run from bitjudge/.
  - per-matrix ||W - ternary(W)|| / ||W|| for all 210 decoder projections of the bf16 master weights (absmean ternary
    projection exactly as transformers' WeightQuant), plus the fraction of entries outside the clip range |W|*s > 1.5;
  - per-layer mean token cosine of hidden states vs the packed ternary release, for the master weights unquantized and
    through the online quantizer, on the same 1,024-token text as r5_ppl_check.py.
Writes results/round5_weight_geometry.json.
"""
import json
import sys

import torch

sys.path.insert(0, "student")
import r5_student as S  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

a = S.ARMS["bitnet_bf16"]
text = open("ROUND4_BRIEF.md").read()[:6000] + "\n\n" + open("LANEA_RESULT.md").read()[:3000]
tok = AutoTokenizer.from_pretrained(S.ARMS["bitnet"]["repo"])
ids = torch.tensor([tok(text).input_ids[:1024]])


def hidden(m):
    with torch.inference_mode():
        return [h[0] for h in m(input_ids=ids, output_hidden_states=True).hidden_states]


m, _ = S.load_model("bitnet_bf16", "cpu", torch.float32)
mats = []
for li, layer in enumerate(m.model.layers):
    for n, p in layer.named_parameters():
        if p.dim() == 2:
            w = p.data.float()
            s = 1.0 / w.abs().mean().clamp(min=1e-5)
            q = (w * s).round().clamp(-1, 1) / s
            mats.append({"layer": li, "name": n, "rel_dist": float((w - q).norm() / w.norm()),
                         "frac_zero": float((q == 0).float().mean()), "frac_beyond_clip": float(((w * s).abs() > 1.5).float().mean())})
H_unq = hidden(m)
del m
mq = AutoModelForCausalLM.from_pretrained(a["repo"], revision=a["revision"], dtype=torch.float32).eval()
H_onl = hidden(mq)
del mq
mt, _ = S.load_model("bitnet", "cpu", torch.float32)
H_ter = hidden(mt)
cs = lambda x, y: float(torch.nn.functional.cosine_similarity(x, y, dim=-1).mean())
layers = [{"hidden_state": k, "cos_unquantized_vs_ternary": cs(H_unq[k], H_ter[k]),
           "cos_online_quantized_master_vs_ternary": cs(H_onl[k], H_ter[k])} for k in range(len(H_ter))]
rd = [x["rel_dist"] for x in mats]
out = {"script": "student/r5_weight_geometry.py", "n_matrices": len(mats),
       "rel_dist_summary": {"mean": sum(rd) / len(rd), "min": min(rd), "max": max(rd)},
       "matrices": mats, "layer_cosines": layers, "text_tokens": int(ids.shape[1])}
json.dump(out, open("results/round5_weight_geometry.json", "w"), indent=1)
print(out["rel_dist_summary"], "n", len(mats))
for L in layers[::5] + [layers[-1]]:
    print(L)
