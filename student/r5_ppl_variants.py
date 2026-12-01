"""Round-5 pre-launch check (ROUND5_RESULT.md): load reports, perplexity, greedy generation and per-layer feature cosines
for (i) the packed ternary release, (ii) the bf16 master weights through the repo online quantizer, (iii) the master
weights unquantized. Same 1,024-token text as r5_ppl_check.py. CPU fp32. Run from bitjudge/."""
import sys, torch, json
sys.path.insert(0,'student'); import r5_student as S
from transformers import AutoModelForCausalLM, AutoTokenizer
text = open('ROUND4_BRIEF.md').read()[:6000] + "\n\n" + open('LANEA_RESULT.md').read()[:3000]
tok = AutoTokenizer.from_pretrained(S.ARMS['bitnet']['repo'])
ids = torch.tensor([tok(text).input_ids[:1024]])
chat = tok.apply_chat_template([{"role":"user","content":"What is the capital of France? Answer in one sentence."}], add_generation_prompt=True, return_tensors="pt")
if not torch.is_tensor(chat): chat = chat["input_ids"]
def run(name, m):
    with torch.inference_mode():
        out = m(input_ids=ids, labels=ids, output_hidden_states=True)
        g = m.generate(chat, max_new_tokens=20, do_sample=False)
    hs = out.hidden_states
    print(name, "ppl %.2f" % torch.exp(out.loss).item(), "| d15 tok-cos-ready", "| gen:", repr(tok.decode(g[0, chat.shape[1]:])), flush=True)
    return [h[0] for h in hs]
R = {}
m, info = AutoModelForCausalLM.from_pretrained(S.ARMS['bitnet']['repo'], dtype=torch.float32, output_loading_info=True)
print("packed load info", {k: len(v) for k, v in info.items()}); R['packed'] = run('packed ternary', m.eval()); del m
a = S.ARMS['bitnet_bf16']
m, info = AutoModelForCausalLM.from_pretrained(a['repo'], revision=a['revision'], dtype=torch.float32, output_loading_info=True)
print("master+online load info", {k: (len(v), list(v)[:3]) for k, v in info.items()}); R['online'] = run('master + online quant', m.eval()); del m
m, tk = S.load_model('bitnet_bf16', 'cpu', torch.float32)
R['unq'] = run('master unquantized', m)
cs = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1)
for L in (1, 5, 10, 15, 17, 30):
    c1, c2 = cs(R['online'][L], R['packed'][L]), cs(R['unq'][L], R['packed'][L])
    print(f"layer {L}: online-vs-packed mean {c1.mean():.4f} min {c1.min():.4f} (min excl tok0 {c1[1:].min():.4f}) | unq-vs-packed mean {c2.mean():.4f} median {c2.median():.4f}")
