"""Round-5 pre-launch check (ROUND5_RESULT.md): LM perplexity of the BitNet b1.58 2B4T bf16 MASTER weights under each
quantization variant, on the first 1,024 tokens of ROUND4_BRIEF.md + LANEA_RESULT.md (CPU, fp32). Run from bitjudge/."""
import sys, torch
sys.path.insert(0,'student'); import r5_student as S
from transformers import AutoTokenizer
text = open('ROUND4_BRIEF.md').read()[:6000] + "\n\n" + open('LANEA_RESULT.md').read()[:3000]
tok = AutoTokenizer.from_pretrained(S.ARMS['bitnet']['repo']); ids = torch.tensor([tok(text).input_ids[:1024]])
m, _ = S.load_model('bitnet_bf16', 'cpu', torch.float32)
W0 = {n: p.data.clone() for n, p in m.model.layers.named_parameters() if p.dim() == 2}
def wq(w): s = 1.0 / w.abs().mean().clamp(min=1e-5); return (w * s).round().clamp(-1, 1) / s
def aq(x): s = 127.0 / x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5); return (x * s).round().clamp(-128, 127) / s
hooks = []
def ppl(name):
    with torch.inference_mode(): print(name, "ppl %.2f" % torch.exp(m(input_ids=ids, labels=ids).loss).item(), flush=True)
ppl("unquantized")
for n, p in m.model.layers.named_parameters():
    if p.dim() == 2: p.data.copy_(wq(W0[n]))
ppl("weights ternary, activations fp32")
for mod in m.model.layers.modules():
    if isinstance(mod, torch.nn.Linear): hooks.append(mod.register_forward_pre_hook(lambda mod, a: (aq(a[0]),)))
ppl("weights ternary + int8 activations (should match packed ~41)")
for n, p in m.model.layers.named_parameters():
    if p.dim() == 2: p.data.copy_(W0[n])
ppl("weights fp, int8 activations only")
rel = [float((W0[n] - wq(W0[n])).norm() / W0[n].norm()) for n in W0]
print("relative |W - ternary(W)| / |W|: mean %.3f min %.3f max %.3f" % (sum(rel)/len(rel), min(rel), max(rel)))
