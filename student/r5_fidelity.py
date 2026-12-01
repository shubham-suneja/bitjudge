"""Round 5: r3_fidelity.py importing r5_student (adds bitnet_bf16). Implementation gate 1 (FOLLOWUP_R3_BRIEF §4): layer replay from the fp8+scale cache vs exact full forward.
Usage: python r3_fidelity.py <arm> <data_dir> <n_items> <device>"""
import json, sys, tempfile, os
import numpy as np, torch
arm, data, n, dev = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, data); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_schema_model as jsm, r5_student as S
torch.manual_seed(0)
dt = torch.float32
m, tok = S.load_model(arm, dev, dt)
d = S.ARMS[arm]["dstar"]
items = [json.loads(l) for l in open(f"{data}/st_train.jsonl")][:n]
encs = [S.encode(jsm, tok, x["request"], arm) for x in items]
tmp = tempfile.mkdtemp()
exact = []
for k, e in enumerate(encs):
    with torch.inference_mode():
        hs = m.model(input_ids=torch.tensor([e.input_ids], device=dev), output_hidden_states=True).hidden_states
    exact.append(hs[d + 2][0].float().cpu())
    S.save_cache(f"{tmp}/{k}", S.bottom_residual(m, e, dev, d))
    assert torch.allclose(S.bottom_residual(m, e, dev, d).cpu(), hs[d][0].float().cpu(), rtol=1e-4, atol=1e-3 * hs[d][0].abs().max().item()), "bottom hook != hidden_states[d*]"
top = S.Top(m, d, lora=True).to(dev).eval()
print("wrapped linear modules:", top.n_wrapped)
def cos(a, b): return torch.nn.functional.cosine_similarity(a, b, dim=-1)
# single items
c1 = []
for k, e in enumerate(encs):
    with torch.inference_mode():
        out = top(S.load_cache(f"{tmp}/{k}").unsqueeze(0).to(dev), torch.ones(1, len(e.input_ids), dtype=torch.long, device=dev))[0].cpu()
    c1.append(cos(out, exact[k]).min().item())
# padded batch (lengths differ) -> padding mask must not leak
L = max(len(e.input_ids) for e in encs)
H = torch.zeros(len(encs), L, m.config.hidden_size); M = torch.zeros(len(encs), L, dtype=torch.long)
for k, e in enumerate(encs):
    H[k, :len(e.input_ids)] = S.load_cache(f"{tmp}/{k}"); M[k, :len(e.input_ids)] = 1
with torch.inference_mode():
    ob = top(H.to(dev), M.to(dev)).cpu()
c2 = [cos(ob[k, :len(e.input_ids)], exact[k]).min().item() for k, e in enumerate(encs)]
print(f"{arm}: lengths {[len(e.input_ids) for e in encs]} | min token cosine single {min(c1):.5f} | padded batch {min(c2):.5f}")
print("GATE1", "PASS" if min(c1 + c2) >= 0.99 else "FAIL")
