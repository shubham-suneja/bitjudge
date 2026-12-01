"""S3 (budget-aware, 2-GPU): frozen-BitNet feature cache -> joint-head distillation at T in {1,2,3,4} -> select T on
validation KL-to-teacher (no gold labels) -> predict. Stages run as separate processes so both T4s work in parallel.

  python run_student.py agree   '<cfg json>'                  fp16 vs fp32 body agreement (GPU given by cfg)
  python run_student.py cache   '<cfg json>' <shard> <n_shards> <device> <train_budget_s>
  python run_student.py train   '<cfg json>' <T,T> <device>
  python run_student.py predict '<cfg json>' <device>

Budget rule (fixed before any run, PHASE3_PREREG addendum B): val + eval items are always cached; train items are
cached in a seeded random order until the per-shard train budget is spent; training then uses exactly the cached
train items (a uniform random subsample if the budget binds). The number used is reported.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def log(*a):
    print(*a, flush=True)


def setup(cfg):
    DATA = Path(cfg["data"])
    sys.path.insert(0, str(DATA))
    import joint_schema_model as jsm
    import student as S
    return DATA, Path(cfg["out"]), Path(cfg["cache"]), jsm, S


def read(path, limit=None):
    out = []
    with open(path) as f:
        for k, line in enumerate(f):
            if limit is not None and k >= limit:
                break
            out.append(json.loads(line))
    return out


def set_names(cfg):
    return ["val"] + list(cfg["eval_sets"]) + ["train"]


def set_file(name):
    return "st_train.jsonl" if name == "train" else ("st_val.jsonl" if name == "val" else f"st_eval_{name}.jsonl")


def train_order(n, seed):
    return np.random.default_rng(seed).permutation(n)


def stage_agree(cfg):
    """fp16 body on cuda:0 vs fp32 body on cfg['device_fp32'] (separate GPUs: the fp32 body alone is ~9.7 GB)."""
    import gc
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    dev32 = cfg["device_fp32"]
    if "cuda" not in dev32:
        log("agreement check skipped on CPU (fp16 is only used on GPU)"); return
    dev16 = "cuda:0" if dev32 != "cuda:0" else "cuda:1"
    b16, tok, emb16 = S.load_body(dev16, torch.float16)
    items = read(DATA / "st_train.jsonl", cfg["agree_n"])
    encs = [S.encode(jsm, tok, x["request"])[0] for x in items]
    h16 = [S.body_hidden(b16, e, dev16)[0].astype(np.float32) for e in encs]
    del b16, emb16
    gc.collect()
    torch.cuda.empty_cache()
    b32, _, emb32 = S.load_body(dev32, torch.float32)
    cos, nonfinite = [], 0
    for e, a in zip(encs, h16):
        nonfinite += int(not np.isfinite(a).all())
        with torch.inference_mode():
            b = b32.model(input_ids=torch.tensor([e.input_ids], device=dev32)).last_hidden_state[0].float().cpu().numpy()
        cos.append(float(np.mean((a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9))))
    del b32, emb32
    gc.collect()
    torch.cuda.empty_cache()
    res = {"n": len(cos), "min_cos": min(cos), "mean_cos": float(np.mean(cos)), "fp16_nonfinite": nonfinite}
    OUT.mkdir(parents=True, exist_ok=True)
    log("fp16/fp32 body agreement:", res)
    # Rule (prereg addendum B): fp16 caching only if min_cos > agree_min_cos AND no non-finite outputs; else fp32.
    res["use_fp16"] = bool(res["min_cos"] > cfg["agree_min_cos"] and nonfinite == 0)
    json.dump(res, open(OUT / "agreement.json", "w"))
    log("body dtype decision:", "fp16" if res["use_fp16"] else "fp32")


def stage_cache(cfg, shard, n_shards, dev, cache_end_ts):
    """cache_end_ts: ABSOLUTE unix time by which this shard must stop caching train items (val+eval always cached
    first; whatever time is left before cache_end_ts goes to train items)."""
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    dtype = torch.float16 if (cfg.get("body_dtype", "fp16") == "fp16" and "cuda" in dev) else torch.float32
    body, tok, _ = S.load_body(dev, dtype)
    log(f"[shard {shard}] body dtype {dtype} on {dev}")
    fallbacks, stats = 0, {}
    for name in set_names(cfg):
        items = read(DATA / set_file(name), cfg.get("limit"))
        idx = list(train_order(len(items), cfg["seed"])) if name == "train" else list(range(len(items)))
        mine = idx[shard::n_shards]
        d = CACHE / name
        d.mkdir(parents=True, exist_ok=True)
        t0, done = time.time(), 0
        for k in mine:
            if name == "train" and time.time() > cache_end_ts:
                log(f"[shard {shard}] train budget reached after {done} items"); break
            p = d / f"{k}.npy"
            if not p.exists():
                enc, _ = S.encode(jsm, tok, items[k]["request"])
                h, fb = S.body_hidden(body, enc, dev)  # non-finite -> flagged, recomputed by `fix` with fp32
                if fb or not np.isfinite(h).all():
                    fallbacks += 1
                    np.save(d / f"{k}.nonfinite.npy", np.zeros(1))
                np.save(p, h)
            done += 1
            if done % 250 == 0:
                log(f"[shard {shard}] {name} {done}/{len(mine)} ({time.time() - t0:.0f}s)")
        stats[name] = {"cached": done, "of": len(mine), "seconds": round(time.time() - t0, 1)}
    json.dump({"stats": stats, "fp16_nonfinite": fallbacks}, open(CACHE / f"shard{shard}.json", "w"))
    log(f"[shard {shard}] done {stats}; non-finite {fallbacks}")


def fix_nonfinite(cfg):
    """Recompute any non-finite fp16 caches with an fp32 body on CPU (expected rare)."""
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    bad = sorted(CACHE.glob("*/*.nonfinite.npy"))
    if not bad:
        return 0
    body, tok, _ = S.load_body("cpu", torch.float32)
    for b in bad:
        name, k = b.parent.name, int(b.name.split(".")[0])
        x = read(DATA / set_file(name))[k]
        enc, _ = S.encode(jsm, tok, x["request"])
        with torch.inference_mode():
            h = body.model(input_ids=torch.tensor([enc.input_ids])).last_hidden_state[0]
        np.save(CACHE / name / f"{k}.npy", h.to(torch.float16).numpy())
        b.unlink()
    return len(bad)


class LazyArr:
    def __init__(self, p):
        self.p = p

    def __array__(self, dtype=None, copy=None):
        a = np.load(self.p)
        return a.astype(dtype) if dtype is not None else a


def load_set(cfg, jsm, S, tok, name, with_targets=True):
    DATA, CACHE = Path(cfg["data"]), Path(cfg["cache"])
    items = read(DATA / set_file(name), cfg.get("limit"))
    out = []
    for k, x in enumerate(items):
        p = CACHE / name / f"{k}.npy"
        if not p.exists():
            continue  # train items beyond the cache budget
        enc, _ = S.encode(jsm, tok, x["request"])
        meta = S.records_meta(enc)
        tg = S.targets_from_teacher(meta, x["targets"]) if (with_targets and "targets" in x) else None
        out.append((meta, LazyArr(p), tg, x["pair_id"]))
    return out


def tokenizer_and_rows(S, dev):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(S.BITNET)
    m = AutoModelForCausalLM.from_pretrained(S.BITNET, dtype=torch.float16)
    emb = m.get_input_embeddings().weight.detach().to(dev)
    del m
    return tok, S.Rows(emb)


def stage_train(cfg, temps, dev):
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    tok, rows = tokenizer_and_rows(S, dev)
    tr = [(m, h, t) for m, h, t, _ in load_set(cfg, jsm, S, tok, "train")]
    va = [(m, h, t) for m, h, t, _ in load_set(cfg, jsm, S, tok, "val")]
    log(f"[{dev}] training on {len(tr)} cached train items, {len(va)} val")
    stop = cfg["t0"] + cfg["hard_stop_hours"] * 3600 - 60 * cfg.get("predict_reserve_min", 0)
    for T in temps:
        head, vkl = S.train_head(jsm, rows, tr, va, dev, T=T, epochs=cfg["epochs"], lr=cfg["lr"], batch=cfg["batch"],
                                 seed=cfg["seed"], log=log, hard_stop=stop)
        torch.save({k: v.detach().cpu() for k, v in head.state_dict().items()}, OUT / f"head_T{T}.pt")
        json.dump({"T": T, "val_kl": vkl, "n_train": len(tr), "n_val": len(va)}, open(OUT / f"val_T{T}.json", "w"))
        log(f"[{dev}] T={T} best val KL(T=1) {vkl:.4f}")


def stage_predict(cfg, dev):
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    vals = {json.load(open(p))["T"]: json.load(open(p)) for p in OUT.glob("val_T*.json")}
    vals = {T: v for T, v in vals.items() if v["val_kl"] != float("inf")}
    assert vals, "no temperature produced a trained head"
    best_T = min(vals, key=lambda T: vals[T]["val_kl"])
    log("selected T =", best_T, {T: round(v["val_kl"], 4) for T, v in sorted(vals.items())})
    tok, rows = tokenizer_and_rows(S, dev)
    (OUT / "all_T").mkdir(exist_ok=True)
    for T in sorted(vals):
        head = S.make_head(jsm, dev)
        head.load_state_dict(torch.load(OUT / f"head_T{T}.pt"))
        for name in ["val"] + list(cfg["eval_sets"]):
            data = load_set(cfg, jsm, S, tok, name, with_targets=False)
            preds = S.predict(jsm, head, rows, [(m, h, t) for m, h, t, _ in data], dev, batch=cfg["batch"])
            fn = (OUT / f"student_{name}_T{T}.jsonl") if T == best_T else (OUT / "all_T" / f"student_{name}_T{T}.jsonl")
            with open(fn, "w") as f:
                for (_, _, _, pid), pr in zip(data, preds):
                    f.write(json.dumps({"pair_id": pid, "probs": pr}) + "\n")
    json.dump({"best_T": best_T, "val": vals}, open(OUT / "selection.json", "w"), indent=1)


if __name__ == "__main__":
    stage, cfg = sys.argv[1], json.loads(sys.argv[2])
    if stage == "agree":
        stage_agree(cfg)
    elif stage == "cache":
        stage_cache(cfg, int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], float(sys.argv[6]))
    elif stage == "fix":
        log("recomputed non-finite caches:", fix_nonfinite(cfg))
    elif stage == "train":
        stage_train(cfg, [int(t) for t in sys.argv[3].split(",")], sys.argv[4])
    elif stage == "predict":
        stage_predict(cfg, sys.argv[3])
