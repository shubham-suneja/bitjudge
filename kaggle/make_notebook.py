"""Generate the Probe-B Kaggle notebook (Clef-27B nf4 on 2xT4 -> GROUNDBENCH distill_dev).

All config lives in CFG (one dict, asserted) — the KAGGLE_RESULT.md dataclass-default lesson.
Cheap checks run first so a misconfiguration fails in minutes, not hours.
Usage: python3 make_notebook.py  -> notebook/bitjudge_clef27.ipynb + kernel-metadata.json
"""
import json
import pprint
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent

CFG = {
    "model": "Cloudflare/clef",
    "flash": "Cloudflare/clef-flash",
    "quant_type": "nf4",
    "double_quant": True,
    "compute_dtype": "float16",          # T4 has no bf16; fp32 fallback is automatic on non-finite smoke
    "max_mem_gib_per_gpu": 13,
    "min_free_disk_gb": 62,              # 27B download is 55.7 GB
    "hard_stop_hours": 4.0,
    "run_clef_sha256": "c6e132f03b991f0faa8880fdfc1ffc9c28ec4def8be13045473b930f73bc3f8c",
    "cases_file": "distill_dev.jsonl",   # set per run by RUNS below
    "out_name": "clef27_distill_dev.jsonl",
    "n_dev": 193,
    "n_fidelity": 40,
    "run_fidelity": True,
    "pins": {"transformers": "5.18.0"},
}

CELLS = []


def cell(src):
    CELLS.append(textwrap.dedent(src).strip("\n"))


def build_cells():
    CELLS.append("# ---- CFG: the ONLY place settings live (asserted below) ----\n"
                 f"CFG = {pprint.pformat(CFG, sort_dicts=False)}\n"
                 "import time\nT0 = time.time()\n"
                 'assert CFG["model"] in ("Cloudflare/clef", "Cloudflare/clef-flash") and CFG["quant_type"] == "nf4"\n'
                 'print("CFG ok")')

    cell("""
    # ---- 1. environment probe: GPUs, RAM, disk, data — fail fast ----
    import os, shutil, subprocess, sys, json, hashlib
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"],
                         capture_output=True, text=True).stdout)
    mem_gb = int(open("/proc/meminfo").read().split()[1]) / 1e6
    print(f"RAM {mem_gb:.1f} GB")
    disk = {}
    for d in ["/kaggle/tmp", "/tmp", "/kaggle/working", "/root"]:
        try:
            os.makedirs(d, exist_ok=True)
            disk[d] = shutil.disk_usage(d).free / 1e9
        except Exception as e:
            disk[d] = -1
    print("free disk GB:", {k: round(v, 1) for k, v in disk.items()})
    CACHE_ROOT = max(disk, key=disk.get)
    assert disk[CACHE_ROOT] >= CFG["min_free_disk_gb"], f"not enough disk for 56 GB download: {disk}"
    DATA = next((d for d, _, f in os.walk("/kaggle/input") if CFG["cases_file"] in f), None)
    assert DATA, f"dataset not mounted; /kaggle/input tree: {list(os.walk('/kaggle/input'))[:5]}"
    sha = hashlib.sha256(open(f"{DATA}/run_clef.py", "rb").read()).hexdigest()
    assert sha == CFG["run_clef_sha256"], f"run_clef.py differs from pre-registered schema: {sha}"
    DEV = [json.loads(l) for l in open(f"{DATA}/{CFG['cases_file']}")]
    SMOKE = [json.loads(l) for l in open(f"{DATA}/smoke.jsonl")]
    FID_IDS = set(json.load(open(f"{DATA}/fidelity_ids.json")))
    assert len(DEV) == CFG["n_dev"] and len(FID_IDS) == CFG["n_fidelity"]
    print("cache root:", CACHE_ROOT, "| data:", DATA, "| dev cases:", len(DEV))
    """)

    cell("""
    # ---- 2. dependencies + bitsandbytes 4-bit sanity on sm_75 ----
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        f"transformers=={CFG['pins']['transformers']}", "bitsandbytes>=0.46", "accelerate>=1.10"],
                       capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
    import torch, transformers, bitsandbytes as bnb, accelerate
    print("torch", torch.__version__, "| transformers", transformers.__version__, "| bnb", bnb.__version__,
          "| accelerate", accelerate.__version__)
    assert transformers.__version__ == CFG["pins"]["transformers"]
    assert torch.cuda.device_count() == 2, f"expected 2xT4, got {torch.cuda.device_count()}"
    lin = bnb.nn.Linear4bit(256, 256, compute_dtype=torch.float16, quant_type="nf4").cuda()
    y = lin(torch.randn(4, 256, device="cuda", dtype=torch.float16))
    assert torch.isfinite(y).all(), "bnb 4-bit forward not finite on this GPU"
    print("bnb nf4 OK on", torch.cuda.get_device_name(0), f"({time.time() - T0:.0f}s elapsed)")
    """)

    cell("""
    # ---- 3. scoring utilities (mirror run_clef.py / joint_schema_model.systemone exactly) ----
    import gc, math
    sys.path.insert(0, DATA)
    from run_clef import QUESTIONS, request_for
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    def download(repo):
        t = time.time()
        path = snapshot_download(repo, cache_dir=f"{CACHE_ROOT}/hf", max_workers=8,
                                 allow_patterns=["*.safetensors", "*.json", "*.py", "*.jinja"])
        shards = [f for f in os.listdir(path) if f.startswith("model-") and f.endswith(".safetensors")]
        idx = json.load(open(f"{path}/model.safetensors.index.json"))
        assert len(shards) == len(set(idx["weight_map"].values())), "missing shards"
        print(f"{repo}: {len(shards)} shards in {time.time() - t:.0f}s, disk free "
              f"{shutil.disk_usage(CACHE_ROOT).free / 1e9:.1f} GB")
        return path

    class RowGetter:  # lets the fp32 head index fp16 lm_head rows across devices without a 5 GB fp32 copy
        def __init__(self, W, dev): self.W, self.dev = W, dev
        def __getitem__(self, idx): return self.W[idx.to(self.W.device)].to(self.dev, torch.float32)

    def load(repo, path, compute):
        sys.path.insert(0, path)
        import joint_schema_model as jsm
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=CFG["quant_type"],
                               bnb_4bit_use_double_quant=CFG["double_quant"], bnb_4bit_compute_dtype=compute)
        mm = {0: f"{CFG['max_mem_gib_per_gpu']}GiB", 1: f"{CFG['max_mem_gib_per_gpu']}GiB", "cpu": "24GiB"}
        t = time.time()
        m = Qwen3_5ForConditionalGeneration.from_pretrained(path, quantization_config=q, dtype=compute,
                                                            device_map="auto", max_memory=mm)
        m.eval()
        placed = set(map(str, m.hf_device_map.values()))
        assert not (placed & {"cpu", "disk"}), f"layers offloaded off-GPU: {placed}"
        head_cfg = json.load(open(f"{path}/joint_head_config.json"))
        head = jsm.JointSchemaHead(**head_cfg)
        head.load_state_dict(load_file(f"{path}/joint_head.safetensors"), strict=True)
        W = m.get_output_embeddings().weight
        head = head.to(W.device, torch.float32).eval()
        tok = AutoTokenizer.from_pretrained(path)
        print(f"{repo} loaded in {time.time() - t:.0f}s; devices {placed}; mem GB "
              f"{[round(torch.cuda.memory_allocated(i) / 1e9, 1) for i in range(2)]}")
        return {"m": m, "head": head, "tok": tok, "jsm": jsm, "rows": RowGetter(W, W.device), "dev": W.device}

    @torch.inference_mode()
    def score(M, case):
        jsm = M["jsm"]
        req = request_for(case)
        enc = jsm.encode_record(M["tok"], req, max_length=16384)
        first = next(M["m"].parameters()).device
        batch = jsm.collate_records([enc], M["tok"].pad_token_id, first)
        tm = M["m"].model.language_model
        out = tm(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False, return_dict=True)
        h = out.last_hidden_state.to(M["dev"], torch.float32)
        assert torch.isfinite(h).all(), "non-finite hidden states"
        logits = M["head"](h, batch["input_ids"].to(M["dev"]), batch["attention_mask"].to(M["dev"]),
                           batch["records"], M["rows"])[0]
        probs = {}
        for qn, ql in zip(enc.questions, logits):
            assert torch.isfinite(ql).all(), f"non-finite logits for {qn.question_id}"
            probs[qn.question_id] = dict(zip(qn.option_ids, ql.float().softmax(-1).tolist()))
        v = probs["verdict"]
        return {"id": case["id"], "probs": v, "pred": max(v, key=v.get),
                "p_supported_as_stated": probs["supported_as_stated"]["true"],
                "p_conflicts": probs["conflicts"]["true"], "p_same_subject": probs["same_subject"]["true"],
                "input_tokens": len(enc.input_ids)}
    @torch.inference_mode()
    def score_request(M, req):
        # Generic: any SystemOne request -> {question_id: {option: p}} (same forward path as score()).
        jsm = M["jsm"]
        enc = jsm.encode_record(M["tok"], req, max_length=16384)
        first = next(M["m"].parameters()).device
        batch = jsm.collate_records([enc], M["tok"].pad_token_id, first)
        out = M["m"].model.language_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                          use_cache=False, return_dict=True)
        h = out.last_hidden_state.to(M["dev"], torch.float32)
        assert torch.isfinite(h).all(), "non-finite hidden states"
        logits = M["head"](h, batch["input_ids"].to(M["dev"]), batch["attention_mask"].to(M["dev"]),
                           batch["records"], M["rows"])[0]
        res = {}
        for qn, ql in zip(enc.questions, logits):
            assert torch.isfinite(ql).all(), f"non-finite logits for {qn.question_id}"
            res[qn.question_id] = dict(zip(qn.option_ids, ql.float().softmax(-1).tolist()))
        return res, len(enc.input_ids)
    print("utilities ready")
    """)

    cell("""
    # ---- 4. download + load Clef-27B nf4 ----
    P27 = download(CFG["model"])
    COMPUTE = getattr(torch, CFG["compute_dtype"])
    M = load(CFG["model"], P27, COMPUTE)
    print(f"elapsed {(time.time() - T0) / 60:.1f} min")
    """)

    cell("""
    # ---- 5. smoke: off-benchmark cases, finiteness, timing; fp32-compute fallback once ----
    def smoke(M):
        rows, ts = [], []
        for c in SMOKE:
            t = time.time(); rows.append(score(M, c)); ts.append(time.time() - t)
        for r in rows:
            s = sum(r["probs"].values())
            assert abs(s - 1) < 1e-3, s
            print(r["id"], {k: round(v, 3) for k, v in r["probs"].items()}, r["input_tokens"], "tok")
        return rows, ts
    try:
        SM, TS = smoke(M)
    except AssertionError as e:
        print("SMOKE FAILED with", CFG["compute_dtype"], "->", e, "| reloading with fp32 compute")
        del M; gc.collect(); torch.cuda.empty_cache()
        COMPUTE = torch.float32
        M = load(CFG["model"], P27, COMPUTE)
        SM, TS = smoke(M)
    per_case = max(TS[1:] or TS)
    proj_h = per_case * CFG["n_dev"] / 3600
    print(f"compute dtype {COMPUTE}; {per_case:.1f}s/case -> projected {proj_h:.2f} h for {CFG['n_dev']} cases")
    assert proj_h < CFG["hard_stop_hours"] - (time.time() - T0) / 3600, "projected scoring exceeds budget"
    """)

    if CFG.get("tasks"):
        cell("""
        # ---- 6. task loop: each task = (file, schema, out); incremental writes; hard stop ----
        import importlib
        if any(t["schema"] == "di" for t in CFG["tasks"]):
            di = importlib.import_module("di_adapter")  # shipped in dataset; sha asserted
            assert hashlib.sha256(open(f"{DATA}/di_adapter.py", "rb").read()).hexdigest() == CFG["di_adapter_sha256"]
        total = sum(sum(1 for _ in open(f"{DATA}/{t['file']}")) for t in CFG["tasks"])
        print("total calls", total, "| projected h", round(per_case * total * CFG["length_factor"] / 3600, 2))
        done = 0
        for t in CFG["tasks"]:
            rows = [json.loads(l) for l in open(f"{DATA}/{t['file']}")]
            with open(f"/kaggle/working/{t['out']}", "w") as f:
                for k, c in enumerate(rows):
                    if (time.time() - T0) / 3600 > CFG["hard_stop_hours"]:
                        print("HARD STOP in", t["file"], "at", k); break
                    t1 = time.time()
                    req = di.build_request(c) if t["schema"] == "di" else request_for({"claim": c["claim"], "excerpt": c["excerpt"]})
                    res, ntok = score_request(M, req)
                    f.write(json.dumps({"pair_id": c["pair_id"], "schema": t["schema"], "probs": res,
                                        "input_tokens": ntok, "seconds": round(time.time() - t1, 2)}) + "\\n")
                    f.flush(); done += 1
                    if done % 100 == 0:
                        print(f"[{done}/{total}] {t['file']} elapsed {(time.time() - T0) / 60:.0f} min", flush=True)
            print("finished task", t["file"], flush=True)
        FID_DONE = 0
        """)
    else:
     cell("""
    # ---- 6. score the case file (incremental writes, hard stop) ----
    OUTF = f"/kaggle/working/{CFG['out_name']}"
    done = 0
    with open(OUTF, "w") as f:
        for k, c in enumerate(DEV):
            if (time.time() - T0) / 3600 > CFG["hard_stop_hours"]:
                print("HARD STOP at case", k); break
            t = time.time(); r = score(M, c); r["seconds"] = round(time.time() - t, 2)
            f.write(json.dumps(r) + "\\n"); f.flush(); done += 1
            if k % 20 == 0:
                print(f"[{k + 1}/{len(DEV)}] {r['seconds']}s  elapsed {(time.time() - T0) / 60:.0f} min", flush=True)
    print("scored", done, "of", len(DEV))
    """)

    cell("""
    # ---- 7. quantisation fidelity: Clef-flash in the SAME nf4/T4 pipeline on 40 dev cases ----
    FID_DONE = 0
    if CFG["run_fidelity"] and (time.time() - T0) / 3600 < CFG["hard_stop_hours"] - 0.4:
        del M; gc.collect(); torch.cuda.empty_cache()
        shutil.rmtree(f"{CACHE_ROOT}/hf/models--Cloudflare--clef", ignore_errors=True)
        PF = download(CFG["flash"])
        MF = load(CFG["flash"], PF, COMPUTE)
        with open("/kaggle/working/clefflash_nf4_fidelity.jsonl", "w") as f:
            for c in DEV:
                if c["id"] in FID_IDS:
                    r = score(MF, c); f.write(json.dumps(r) + "\\n"); f.flush(); FID_DONE += 1
    print("fidelity cases", FID_DONE)
    """)

    cell("""
    # ---- 8. summary ----
    json.dump({"cfg": CFG, "compute_dtype_used": str(COMPUTE), "dev_scored": done, "fidelity_scored": FID_DONE,
               "smoke": SM, "smoke_seconds": TS, "wall_min": round((time.time() - T0) / 60, 1),
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "bitsandbytes": bnb.__version__}},
              open("/kaggle/working/result.json", "w"), indent=1)
    print(open("/kaggle/working/result.json").read())
    """)


DI_SHA = "95648f14d75174124fbeea82302466ae29151e1c1bef877515d6fad200aca31c"
RUNS = {  # run name -> (kernel slug, CFG overrides)
    "label_di": ("bitjudge-label-di", {"tasks": [
        {"file": "di_rt_test.jsonl", "schema": "di", "out": "t27_rt_test.jsonl"},
        {"file": "di_platt.jsonl", "schema": "di", "out": "t27_platt.jsonl"},
        {"file": "di_val.jsonl", "schema": "di", "out": "t27_val.jsonl"},
        {"file": "di_resp_train.jsonl", "schema": "di", "out": "t27_resp_train.jsonl"}],
        "run_fidelity": False, "hard_stop_hours": 11.5, "length_factor": 1.2, "di_adapter_sha256": DI_SHA}),
    "label_r3a": ("bitjudge-label-r3a", {"tasks": [{"file": "di_resp2a.jsonl", "schema": "di", "out": "t27_resp2a.jsonl"}],
        "run_fidelity": False, "hard_stop_hours": 5.6, "length_factor": 1.0, "di_adapter_sha256": DI_SHA}),
    "label_r3b": ("bitjudge-label-r3b", {"tasks": [{"file": "di_resp2b.jsonl", "schema": "di", "out": "t27_resp2b.jsonl"}],
        "run_fidelity": False, "hard_stop_hours": 5.6, "length_factor": 1.0, "di_adapter_sha256": DI_SHA}),
    "flash_rt": ("bitjudge-flash-rt", {"model": "Cloudflare/clef-flash", "tasks": [
        {"file": "di_rt_test.jsonl", "schema": "di", "out": "flash_rt_test.jsonl"}],
        "run_fidelity": False, "hard_stop_hours": 6.0, "length_factor": 1.2, "di_adapter_sha256": DI_SHA}),
    "label_clef": ("bitjudge-label-clef", {"tasks": [
        {"file": "corpus_sent_train.jsonl", "schema": "clef", "out": "t27_sent_train.jsonl"},
        {"file": "corpus_arxiv_train.jsonl", "schema": "clef", "out": "t27_arxiv_train.jsonl"}],
        "run_fidelity": False, "hard_stop_hours": 11.5, "length_factor": 1.0}),
    "probe": ("bitjudge-clef27", {}),
    "heldout": ("bitjudge-clef27-heldout", {"cases_file": "heldout_test.jsonl", "out_name": "clef27_heldout_test.jsonl",
                                            "n_dev": 219, "run_fidelity": False}),
}


def main(run="probe"):
    slug, over = RUNS[run]
    CFG.update(over)
    CELLS.clear()
    build_cells()
    OUT = HERE / f"notebook_{run}"
    OUT.mkdir(parents=True, exist_ok=True)
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": c.splitlines(keepends=True)} for c in CELLS],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (OUT / "bitjudge_clef27.ipynb").write_text(json.dumps(nb, indent=1))
    (OUT / "kernel-metadata.json").write_text(json.dumps({
        "id": f"shubhamsuneja/{slug}", "title": slug, "code_file": "bitjudge_clef27.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": True, "dataset_sources": ["shubhamsuneja/bitjudge-data"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "probe")
