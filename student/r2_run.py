"""Round-2 stage runner (FOLLOWUP_BRIEF.md). One arm per Kaggle session; stages are separate processes.

  python r2_run.py agree        CFG                         (control arm only) fp16 vs fp32 features, 50 items
  python r2_run.py cache        CFG shard n_shards device cache_end_ts phase(A|B)
  python r2_run.py prune        CFG                         delete non-selected depths after select_layer
  python r2_run.py layer        CFG depth[,depth] device    Stage L: T=1, cfg.layer_epochs, cosine
  python r2_run.py select_layer CFG
  python r2_run.py conv         CFG T[,T] device            Stage C: selected depth, <= cfg.conv_epochs, early stop
  python r2_run.py gate         CFG device                  select student (min val KL), RAGTruth-val AUROC -> gate.json
  python r2_run.py predict      CFG device                  student (+ other Stage-C T) on val/rt/gb/platt
CFG is a JSON string: data, out, cache, arm, seed, deadline_ts, layer_epochs, conv_epochs, patience, lr, batch,
body_dtype, agree_n, agree_min_cos, [limit], [train_ids_file].
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

EVAL_SETS = ["rt", "gb", "platt"]


def log(*a):
    print(*a, flush=True)


def setup(cfg):
    DATA = Path(cfg["data"])
    sys.path.insert(0, str(DATA))
    import joint_schema_model as jsm
    import r2_student as S
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    return DATA, out, Path(cfg["cache"]), jsm, S


def read(path, limit=None):
    rows = []
    with open(path) as f:
        for k, line in enumerate(f):
            if limit is not None and k >= limit:
                break
            rows.append(json.loads(line))
    return rows


def set_file(name):
    return {"train": "st_train.jsonl", "val": "st_val.jsonl"}.get(name, f"st_eval_{name}.jsonl")


def train_order(cfg, n):
    if cfg.get("train_ids_file"):
        return [int(i) for i in json.load(open(cfg["train_ids_file"]))]
    return list(np.random.default_rng(cfg["seed"]).permutation(n))


def body_dtype(cfg):
    return torch.float16 if cfg["body_dtype"] == "fp16" else torch.float32


def stage_agree(cfg):
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    arm = cfg["arm"]
    depths = S.BODIES[arm]["depths"]
    items = read(DATA / "st_train.jsonl", cfg["agree_n"])
    d16, d32 = cfg.get("agree_devices", ["cuda:0", "cuda:1"])
    b16, tok = S.load_body(arm, d16, torch.float16)
    encs = [S.encode(jsm, tok, x["request"], arm) for x in items]
    f16 = [S.depth_features(b16, e, d16, depths) for e in encs]
    del b16
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    b32, _ = S.load_body(arm, d32, torch.float32)
    cos, nonfinite = [], 0
    for e, (fa, bad) in zip(encs, f16):
        nonfinite += int(bad)
        fb, _ = S.depth_features(b32, e, d32, depths)
        for d in depths:
            a, b = fa[d].astype(np.float32), fb[d].astype(np.float32)
            cos.append(float(np.mean((a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9))))
    res = {"n_items": len(encs), "min_cos": float(np.nanmin(cos)) if cos else None, "fp16_nonfinite": nonfinite}
    res["use_fp16"] = bool(nonfinite == 0 and res["min_cos"] is not None and res["min_cos"] > cfg["agree_min_cos"])
    json.dump(res, open(OUT / "agreement.json", "w"))
    log("agreement:", res)


def _dir_bytes(root):
    tot = 0
    for p in Path(root).rglob("*.npy"):
        try:
            tot += p.stat().st_size
        except FileNotFoundError:
            pass
    return tot


def stage_cache(cfg, shard, n_shards, device, cache_end, phase):
    """Phase A: val + the first `stageL_train_n` items of the seeded train order, at ALL depths (Stage L).
    Phase B: eval sets + the remaining train items, at the SELECTED depth only (layer.json).
    Train caching stops at `cache_end` (time) or when this shard's share of the disk guard is used (bytes)."""
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    arm = cfg["arm"]
    if phase == "A":
        depths = S.BODIES[arm]["depths"]
    else:
        depths = [json.load(open(OUT / "layer.json"))["depth"]]
    dev = device if torch.cuda.is_available() or device == "cpu" else "cpu"
    body, tok = S.load_body(arm, dev, body_dtype(cfg))
    guard = cfg["disk_guard_gb"] * 1e9
    used0 = _dir_bytes(CACHE) if CACHE.exists() else 0
    written = 0
    log(f"[{arm} {phase} shard {shard}] body {cfg['body_dtype']} on {dev}; depths {depths}; cache {used0 / 1e9:.1f} GB")
    stats, nonfinite, cached_train = {}, 0, []
    names = ["val", "train"] if phase == "A" else EVAL_SETS + ["train"]
    for name in names:
        items = read(DATA / set_file(name), cfg.get("limit"))
        if name == "train":
            order = train_order(cfg, len(items))
            n_sub = min(cfg["stageL_train_n"], len(order))
            order = order[:n_sub] if phase == "A" else order[n_sub:]
        else:
            order = list(range(len(items)))
        mine = order[shard::n_shards]
        for d in depths:
            (CACHE / name / str(d)).mkdir(parents=True, exist_ok=True)
        t0, done = time.time(), 0
        for k in mine:
            if name == "train" and phase == "B":
                if time.time() > cache_end:
                    log(f"[{arm} B shard {shard}] train cache deadline after {done} items"); break
                if used0 + n_shards * written > guard:
                    log(f"[{arm} B shard {shard}] disk guard {cfg['disk_guard_gb']} GB reached after {done} items"); break
            if not all((CACHE / name / str(d) / f"{k}.npy").exists() for d in depths):
                enc = S.encode(jsm, tok, items[k]["request"], arm)
                feats, bad = S.depth_features(body, enc, dev, depths)
                nonfinite += int(bad)
                for d in depths:
                    fp = CACHE / name / str(d) / f"{k}.npy"
                    S.save_feat(fp, feats[d])
                    written += fp.stat().st_size
            if name == "train":
                cached_train.append(int(k))
            done += 1
            if done % 250 == 0:
                log(f"[{arm} {phase} shard {shard}] {name} {done}/{len(mine)} ({time.time() - t0:.0f}s)")
        stats[name] = {"cached": done, "of": len(mine), "seconds": round(time.time() - t0, 1)}
    json.dump({"phase": phase, "stats": stats, "nonfinite_items": nonfinite, "train_ids": cached_train,
               "written_gb": round(written / 1e9, 2)}, open(OUT / f"cache_{phase}_shard{shard}.json", "w"))
    log(f"[{arm} {phase} shard {shard}] done {stats}; wrote {written / 1e9:.1f} GB; non-finite items {nonfinite}")
    assert nonfinite == 0, f"{nonfinite} items had non-finite features in {cfg['body_dtype']}"


def stage_prune(cfg):
    """After select_layer: delete cached depths that were not selected (frees ~2/3 of Phase-A disk)."""
    import shutil
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    keep = str(json.load(open(OUT / "layer.json"))["depth"])
    freed = 0
    for name_dir in CACHE.iterdir():
        for d in name_dir.iterdir():
            if d.is_dir() and d.name != keep:
                freed += _dir_bytes(d)
                shutil.rmtree(d)
    log(f"pruned non-selected depths; kept {keep}; freed {freed / 1e9:.1f} GB; cache now {_dir_bytes(CACHE) / 1e9:.1f} GB")


class LazyArr:
    def __init__(self, p):
        self.p = p

    def __array__(self, dtype=None, copy=None):
        import r2_student as S
        return S.load_feat(self.p, dtype or np.float32)


def load_set(cfg, jsm, S, tok, name, depth, with_targets=True):
    DATA, CACHE = Path(cfg["data"]), Path(cfg["cache"])
    items = read(DATA / set_file(name), cfg.get("limit"))
    out = []
    for k, x in enumerate(items):
        p = CACHE / name / str(depth) / f"{k}.npy"
        if not p.exists():
            continue
        enc = S.encode(jsm, tok, x["request"], cfg["arm"])
        meta = S.records_meta(enc)
        tg = S.targets_from_teacher(meta, x["targets"]) if (with_targets and "targets" in x) else None
        out.append((meta, LazyArr(p), tg, x["pair_id"]))
    return out


def tokenizer(S, arm):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(S.BODIES[arm]["repo"])


def _train_and_save(cfg, S, jsm, tag, depth, T, epochs, patience, device):
    tok = tokenizer(S, cfg["arm"])
    W, hidden = S.embeddings(cfg["arm"], device)
    rows = S.Rows(W)
    tr = [(m, h, t) for m, h, t, _ in load_set(cfg, jsm, S, tok, "train", depth)]
    va = [(m, h, t) for m, h, t, _ in load_set(cfg, jsm, S, tok, "val", depth)]
    log(f"[{tag}] depth {depth} T={T}: {len(tr)} train, {len(va)} val on {device}")
    head, vkl, hist, steps, best_ep = S.train(jsm, rows, tr, va, device, hidden, T, epochs, patience, lr=cfg["lr"],
                                              batch=cfg["batch"], seed=cfg["seed"], log=log,
                                              deadline=cfg["deadline_ts"])
    OUT = Path(cfg["out"])
    torch.save({k: v.detach().cpu() for k, v in head.state_dict().items()}, OUT / f"head_{tag}.pt")
    json.dump({"tag": tag, "depth": depth, "T": T, "val_kl": vkl, "best_epoch": best_ep, "steps": steps,
               "n_train": len(tr), "n_val": len(va), "history": hist}, open(OUT / f"{tag}.json", "w"), indent=1)


def stage_layer(cfg, depths, device):
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    for d in depths:
        _train_and_save(cfg, S, jsm, f"stageL_d{d}", d, 1, cfg["layer_epochs"], patience=99, device=device)


def stage_select_layer(cfg):
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    res = {json.load(open(p))["depth"]: json.load(open(p))["val_kl"] for p in OUT.glob("stageL_d*.json")}
    finite = {d: v for d, v in res.items() if v != float("inf")}
    assert finite, f"no Stage-L head trained: {res}"
    best = min(finite, key=finite.get)
    json.dump({"depth": best, "stageL_val_kl": res}, open(OUT / "layer.json", "w"))
    log("Stage L val KL by depth:", res, "-> selected depth", best)


def stage_conv(cfg, temps, device):
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    depth = json.load(open(OUT / "layer.json"))["depth"]
    for T in temps:
        _train_and_save(cfg, S, jsm, f"stageC_T{T}", depth, T, cfg["conv_epochs"], cfg["patience"], device)


def _selected(OUT):
    res = {json.load(open(p))["T"]: json.load(open(p)) for p in OUT.glob("stageC_T*.json")}
    finite = {T: r for T, r in res.items() if r["val_kl"] != float("inf")}
    assert finite, "no Stage-C head trained"
    T = min(finite, key=lambda t: finite[t]["val_kl"])
    return T, res


def _heads_and_rows(cfg, S, jsm, device, depth):
    W, hidden = S.embeddings(cfg["arm"], device)
    return S.Rows(W), hidden


def avg_ranks(x):
    """1-based ranks with ties averaged (== scipy.stats.rankdata), numpy only."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def stage_gate(cfg, device):
    """Selected student's RAGTruth-val AUROC (gold) -> gate.json. Runs BEFORE any test-set prediction."""
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    T, res = _selected(OUT)
    depth = res[T]["depth"]
    tok = tokenizer(S, cfg["arm"])
    rows, hidden = _heads_and_rows(cfg, S, jsm, device, depth)
    head = S.make_head(jsm, hidden, device)
    head.load_state_dict(torch.load(OUT / f"head_stageC_T{T}.pt"))
    data = [x for x in load_set(cfg, jsm, S, tok, "val", depth, with_targets=False) if x[3].startswith("rt-val-")]
    preds = S.predict(jsm, head, rows, [(m, h, t) for m, h, t, _ in data], device, hidden)
    gold = json.load(open(DATA / "gold_rt_val.json"))
    p = np.array([pr["q"]["true"] for pr in preds])
    y = np.array([gold[x[3]] for x in data], dtype=int)
    r = avg_ranks(p)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    auroc = float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
    g = {"arm": cfg["arm"], "selected_T": T, "depth": depth, "n": len(y), "auroc_rt_val": auroc,
         "threshold": 0.85, "PASS": bool(auroc >= 0.85), "stageC": {t: r["val_kl"] for t, r in res.items()}}
    json.dump(g, open(OUT / "gate.json", "w"), indent=1)
    log("GATE:", g)


def stage_predict(cfg, device):
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    assert (OUT / "gate.json").exists(), "gate must be computed before any test prediction"
    T_sel, res = _selected(OUT)
    tok = tokenizer(S, cfg["arm"])
    (OUT / "all_T").mkdir(exist_ok=True)
    for T, r in sorted(res.items()):
        if r["val_kl"] == float("inf"):
            continue
        depth = r["depth"]
        rows, hidden = _heads_and_rows(cfg, S, jsm, device, depth)
        head = S.make_head(jsm, hidden, device)
        head.load_state_dict(torch.load(OUT / f"head_stageC_T{T}.pt"))
        for name in ["val"] + EVAL_SETS:
            data = load_set(cfg, jsm, S, tok, name, depth, with_targets=False)
            preds = S.predict(jsm, head, rows, [(m, h, t) for m, h, t, _ in data], device, hidden)
            fn = (OUT / f"student_{name}.jsonl") if T == T_sel else (OUT / "all_T" / f"student_{name}_T{T}.jsonl")
            with open(fn, "w") as f:
                for (_, _, _, pid), pr in zip(data, preds):
                    f.write(json.dumps({"pair_id": pid, "probs": pr}) + "\n")
    json.dump({"selected_T": T_sel, "depth": res[T_sel]["depth"],
               "stageC": {t: {k: r[k] for k in ("val_kl", "best_epoch", "steps", "n_train")} for t, r in res.items()}},
              open(OUT / "selection.json", "w"), indent=1)
    log("predict done; selected T", T_sel)


if __name__ == "__main__":
    stage, cfg = sys.argv[1], json.loads(sys.argv[2])
    a = sys.argv[3:]
    {"agree": lambda: stage_agree(cfg),
     "cache": lambda: stage_cache(cfg, int(a[0]), int(a[1]), a[2], float(a[3]), a[4]),
     "prune": lambda: stage_prune(cfg),
     "layer": lambda: stage_layer(cfg, [int(x) for x in a[0].split(",")], a[1]),
     "select_layer": lambda: stage_select_layer(cfg),
     "conv": lambda: stage_conv(cfg, [int(x) for x in a[0].split(",")], a[1]),
     "gate": lambda: stage_gate(cfg, a[0]),
     "predict": lambda: stage_predict(cfg, a[0])}[stage]()
