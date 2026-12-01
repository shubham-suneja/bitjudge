"""Round-3 stage runner (FOLLOWUP_R3_BRIEF.md + addendum R3-A), for a single-GPU vast.ai host (or CPU smoke).

  python r3_run.py cache   CFG                  bottom pass (layers 1..d*) -> fp8+scale residual cache (resumable)
  python r3_run.py train   CFG seed             LoRA(2 layers)+head distillation, T=1, resumable checkpoints
  python r3_run.py gate    CFG                  seed-0 student: RAGTruth-val AUROC -> gate.json (BEFORE test)
  python r3_run.py predict CFG                  seed 0 (+ seed 1) predictions on val/rt/gb/platt
CFG JSON: data, out, cache, arm, device, body_dtype, K, disk_guard_gb, max_epochs, patience, lr, batch, micro,
          ckpt_min, deadline_ts, reserve_min, [limit]
Outputs mirror round 2 (eval_round2.py works unchanged): <out>/gate.json, selection.json, student_*.jsonl (seed 0),
<out>/seed1/student_*.jsonl, train_seed{s}.json, budget.json, cache.json.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

EVAL_SETS = ["rt", "gb", "platt"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def setup(cfg):
    DATA = Path(cfg["data"])
    sys.path.insert(0, str(DATA))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import joint_schema_model as jsm
    import r3_student as S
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


def train_ids(cfg, n):
    """Fixed train cap K: the first K items of one seeded permutation (identical for both arms)."""
    perm = np.random.default_rng(20261003).permutation(n)
    return [int(i) for i in perm[: min(cfg["K"], n)]]


def dtype_of(cfg):
    return torch.float16 if cfg["body_dtype"] == "fp16" else torch.float32


def _dir_bytes(root):
    return sum(p.stat().st_size for p in Path(root).rglob("*.npy")) if Path(root).exists() else 0


def stage_cache(cfg):
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    arm, dev = cfg["arm"], cfg["device"]
    d = S.ARMS[arm]["dstar"]
    m, tok = S.load_model(arm, dev, dtype_of(cfg))
    guard, used, stats = cfg["disk_guard_gb"] * 1e9, _dir_bytes(CACHE), {}
    for name in ["val"] + EVAL_SETS + ["train"]:
        items = read(DATA / set_file(name), cfg.get("limit"))
        order = train_ids(cfg, len(items)) if name == "train" else list(range(len(items)))
        (CACHE / name).mkdir(parents=True, exist_ok=True)
        t0, done, stopped = time.time(), 0, None
        for k in order:
            pre = CACHE / name / str(k)
            if not Path(f"{pre}.scale.npy").exists():
                if name == "train" and used > guard:
                    stopped = "disk_guard"
                    break
                h = S.bottom_residual(m, S.encode(jsm, tok, items[k]["request"], arm), dev, d)
                assert torch.isfinite(h).all(), f"non-finite bottom residual ({name} {k}) in {cfg['body_dtype']}"
                used += S.save_cache(str(pre), h)
            done += 1
            if done % 500 == 0:
                log(f"[{arm}] cache {name} {done}/{len(order)} ({time.time() - t0:.0f}s, {used / 1e9:.1f} GB)")
        stats[name] = {"cached": done, "of": len(order), "seconds": round(time.time() - t0, 1), "stopped": stopped}
    json.dump({"stats": stats, "gb": round(used / 1e9, 2), "dstar": d}, open(OUT / "cache.json", "w"), indent=1)
    log(f"[{arm}] cache done {stats} total {used / 1e9:.1f} GB")


def _load_top_and_rows(cfg, S):
    """Only the two replay layers + rotary + the embedding table go to the device; the rest of the body is dropped."""
    import gc
    m, tok = S.load_model(cfg["arm"], "cpu", torch.float32)          # replay layers + adapters run in fp32 (both arms)
    top = S.Top(m, S.ARMS[cfg["arm"]]["dstar"], lora=True)
    W = m.get_input_embeddings().weight.detach().to(torch.float16)
    m.model.layers = torch.nn.ModuleList()
    del m
    gc.collect()
    top = top.to(cfg["device"])
    S.freeze_all_but_adapters(top)
    return top, S.Rows(W.to(cfg["device"])), tok


def _items(cfg, jsm, S, tok, name, with_targets=True):
    DATA, CACHE = Path(cfg["data"]), Path(cfg["cache"])
    rows = read(DATA / set_file(name), cfg.get("limit"))
    out = []
    for k, x in enumerate(rows):
        pre = CACHE / name / str(k)
        if not Path(f"{pre}.scale.npy").exists():
            continue
        meta = S.records_meta(S.encode(jsm, tok, x["request"], cfg["arm"]))
        tg = S.targets_from_teacher(meta, x["targets"]) if (with_targets and "targets" in x) else None
        out.append((meta, str(pre), tg, x["pair_id"]))
    return out


def _n_targets(tg_list):
    return sum(1 for tg in tg_list for t in tg if t is not None)


def _step(jsm, S, top, head, rows, batch, cfg, train=True):
    """One optimiser step's worth of loss over `batch`, accumulated over micro-batches (same objective as batch 8)."""
    total = max(1, _n_targets([b[2] for b in batch]))
    loss_val = 0.0
    for i in range(0, len(batch), cfg["micro"]):
        mb = batch[i:i + cfg["micro"]]
        out = S.forward_batch(jsm, top, head, rows, [b[0] for b in mb], [b[1] for b in mb], cfg["device"])
        n_mb = _n_targets([b[2] for b in mb])
        if n_mb == 0:
            continue
        loss = S.kd_loss(out, [b[2] for b in mb]) * (n_mb / total)
        if train:
            loss.backward()
        loss_val += float(loss.detach())
    return loss_val


@torch.no_grad()
def _val_kl(jsm, S, top, head, rows, val, cfg):
    top.eval(); head.eval()
    tot, n = 0.0, 0
    for i in range(0, len(val), cfg["batch"]):
        b = val[i:i + cfg["batch"]]
        tot += _step(jsm, S, top, head, rows, b, cfg, train=False) * len(b)
        n += len(b)
    return tot / max(n, 1)


def _atomic_save(obj, path):
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def stage_train(cfg, seed):
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    top, rows, tok = _load_top_and_rows(cfg, S)
    fp0 = S.fingerprint(top)
    tr = _items(cfg, jsm, S, tok, "train")
    va = _items(cfg, jsm, S, tok, "val")
    head = S.make_head(jsm, top.config.hidden_size, cfg["device"], seed)
    params = list(head.parameters()) + top.adapter_params()
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01)
    ck_path, budget_path = OUT / f"ckpt_seed{seed}.pt", OUT / "budget.json"
    state = {"epoch": 0, "step": 0, "max_epochs": cfg["max_epochs"], "n_train": len(tr), "history": [],
             "best": float("inf"), "bad": 0, "done": False, "plateau_ts": None, "plateau_epoch": None,
             "stop_reason": None}
    if ck_path.exists():                                                   # resume after a host failure / restart
        ck = torch.load(ck_path, map_location=cfg["device"], weights_only=False)
        head.load_state_dict(ck["head"]); top.load_state_dict(ck["top"], strict=False); opt.load_state_dict(ck["opt"])
        state = ck["state"]
        log(f"[seed {seed}] resumed at epoch {state['epoch']} step {state['step']}")
        cont = state.get("continuation")
        if cont and cont.get("resumed_ts") is None:      # amendment R3-C: continuation of a cap_bound seed (r3_continue.py)
            cont["resumed_ts"] = time.time()             # the +1 h window counts training wall time only: skip the gap
            cont["gap_s"] = cont["resumed_ts"] - cont["cap_ts"]
            if state["plateau_ts"] is not None:
                state["plateau_ts"] += cont["gap_s"]
            log(f"[seed {seed}] CONTINUATION after cap_bound: gap {cont['gap_s']:.0f}s excluded from the plateau window")
    if state["done"]:
        log(f"[seed {seed}] already done"); return
    tr = tr[: state["n_train"]]
    steps_per_epoch = math.ceil(len(tr) / cfg["batch"])

    def lr_lambda(s):
        if cfg.get("stop_rule") == "plateau_plus":       # amendment R3-B: open-ended -> warm-up (6% of epoch 1) then constant
            warm = max(1, int(0.06 * steps_per_epoch))
            return (s + 1) / warm if s < warm else 1.0
        total = max(1, state["max_epochs"] * steps_per_epoch)
        warm = max(1, int(0.06 * total))
        return (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))
    log(f"[seed {seed}] {len(tr)} train, {len(va)} val; trainable "
        f"{sum(p.numel() for p in top.adapter_params())} adapter + {sum(p.numel() for p in head.parameters())} head params")
    last_ck, t_step0, timed = time.time(), None, False
    while state["epoch"] < state["max_epochs"]:
        order = np.random.default_rng(seed * 1000 + state["epoch"]).permutation(len(tr))
        top.train(); head.train()
        run, k0, restart = 0.0, state["step"], False
        stop_now = None
        for b in range(state["step"] * cfg["batch"], len(order), cfg["batch"]):
            if cfg.get("stop_rule") == "plateau_plus":
                if state["plateau_ts"] is not None and time.time() > state["plateau_ts"] + 3600 * cfg["plus_hours"]:
                    stop_now = "plateau_plus_1h"
                    break
                # amendment 2026-10-09 06:18 CEST (Shubham): no wall caps — skipped when <job root>/NO_CAP exists
                if (not (Path(cfg["out"]).parent.parent / "NO_CAP").exists()
                        and time.time() > cfg["deadline_ts"] - 60 * cfg["reserve_min"]):
                    stop_now = "cap_bound"
                    break
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * lr_lambda(state["epoch"] * steps_per_epoch + state["step"])
            opt.zero_grad(set_to_none=True)
            loss = _step(jsm, S, top, head, rows, [tr[i] for i in order[b:b + cfg["batch"]]], cfg)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            run += loss
            state["step"] += 1
            if t_step0 is None:
                t_step0 = time.time()
            n_time = cfg.get("budget_after_steps", 100)                # pre-registered: 100
            if not timed and state["step"] - k0 == n_time + 1:             # budget rule after n_time timed steps
                timed = True
                step_s = (time.time() - t_step0) / n_time
                _budget(cfg, state, step_s, steps_per_epoch, budget_path, seed)
                if state["n_train"] < len(tr):           # prefix subsample: restart this epoch on the shorter list
                    tr = tr[: state["n_train"]]
                    steps_per_epoch = math.ceil(len(tr) / cfg["batch"])
                    state["step"], restart = 0, True
                    break
            if time.time() - last_ck > 60 * cfg["ckpt_min"]:
                _atomic_save({"head": head.state_dict(), "top": {k: v for k, v in top.state_dict().items()
                              if ".A." in k or ".B." in k}, "opt": opt.state_dict(), "state": state}, ck_path)
                last_ck = time.time()
        if restart:
            continue
        vkl = _val_kl(jsm, S, top, head, rows, va, cfg)
        state["history"].append({"epoch": state["epoch"] + 1, "train_kd": run / max(1, state["step"] - k0), "val_kl": vkl,
                                 "partial": stop_now is not None, "steps": state["step"] - k0,
                                 "t": round(time.time(), 1)})
        log(f"[seed {seed}] epoch {state['epoch'] + 1}/{state['max_epochs']} train_kd {run / max(1, state['step'] - k0):.4f} val_kl {vkl:.4f}")
        improved = vkl < state["best"]
        if improved:
            state["best"] = vkl
            _atomic_save({"head": head.state_dict(), "top": {k: v for k, v in top.state_dict().items() if ".A." in k or ".B." in k},
                          "epoch": state["epoch"] + 1, "val_kl": vkl}, OUT / f"best_seed{seed}.pt")
        cont = state.get("continuation")
        if cont is not None:      # R3-C: plateau detection ignores the cap-time eval (selection still sees it)
            improved = vkl < cont["plateau_best"]
            cont["plateau_best"] = min(cont["plateau_best"], vkl)
        state["bad"] = 0 if improved else state["bad"] + 1
        if cfg.get("stop_rule") == "plateau_plus":
            if stop_now:
                state["stop_reason"] = stop_now
                log(f"[seed {seed}] stop: {stop_now} at epoch {state['epoch'] + 1} (partial), best val KL {state['best']:.4f}")
                state["epoch"] += 1
                break
            if state["bad"] >= cfg["patience"] and state["plateau_ts"] is None:
                state["plateau_ts"], state["plateau_epoch"] = time.time(), state["epoch"] + 1
                log(f"[seed {seed}] PLATEAU at epoch {state['epoch'] + 1}: continuing {cfg['plus_hours']} h of wall time")
        state["epoch"] += 1
        state["step"] = 0
        _atomic_save({"head": head.state_dict(), "top": {k: v for k, v in top.state_dict().items() if ".A." in k or ".B." in k},
                      "opt": opt.state_dict(), "state": state}, ck_path)
        if cfg.get("stop_rule") != "plateau_plus" and state["bad"] > cfg["patience"] - 1:
            log(f"[seed {seed}] early stop after epoch {state['epoch']}")
            break
    assert abs(S.fingerprint(top) - fp0) < 1e-6 * max(1.0, abs(fp0)), "frozen base weights changed during training!"
    state["done"] = True
    _atomic_save({"head": head.state_dict(), "top": {k: v for k, v in top.state_dict().items() if ".A." in k or ".B." in k},
                  "opt": opt.state_dict(), "state": state}, ck_path)
    if state["stop_reason"] is None:
        state["stop_reason"] = "max_epochs" if state["epoch"] >= state["max_epochs"] else "early_stop"
    json.dump({"seed": seed, "best_val_kl": state["best"], "n_train": state["n_train"], "max_epochs": state["max_epochs"],
               "stop_rule": cfg.get("stop_rule"), "plateau_epoch": state["plateau_epoch"], "stop_reason": state["stop_reason"],
               "history": state["history"], "base_fingerprint_unchanged": True}, open(OUT / f"train_seed{seed}.json", "w"), indent=1)
    log(f"[seed {seed}] done; best val KL {state['best']:.4f}")


def _budget(cfg, state, step_s, steps_per_epoch, path, seed):
    """Brief §5 rule, decided ONCE (first seed to reach step 100 writes budget.json; the other seed adopts it)."""
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        for _ in range(600):
            try:
                b = json.load(open(path)); break
            except (json.JSONDecodeError, FileNotFoundError):
                time.sleep(1)
        state["max_epochs"], state["n_train"] = b["max_epochs"], b["n_train"]
        log(f"[seed {seed}] adopted budget {b}")
        return
    left = cfg["deadline_ts"] - time.time() - 60 * cfg["reserve_min"]
    epoch_s = steps_per_epoch * step_s   # step_s is MEASURED while both seeds share the GPU (round-3 bug 1: no extra x2)
    max_ep, n_train, rule = state["max_epochs"], state["n_train"], "none"
    if max_ep * epoch_s > left:
        max_ep, rule = max(2, int(left // epoch_s)), "cut_epochs"
        if 2 * epoch_s > left:
            n_train = max(cfg["batch"], int(left / (2 * step_s)) * cfg["batch"])
            n_train, rule = min(n_train, state["n_train"]), "prefix_subsample"
    b = {"step_s": step_s, "epoch_s_shared_gpu": epoch_s, "left_s": left, "max_epochs": max_ep, "n_train": n_train, "rule": rule}
    with os.fdopen(fd, "w") as f:
        json.dump(b, f)
    state["max_epochs"], state["n_train"] = max_ep, n_train
    log(f"[seed {seed}] budget decision {b}")


def _student(cfg, S, jsm, seed):
    OUT = Path(cfg["out"])
    top, rows, tok = _load_top_and_rows(cfg, S)
    head = S.make_head(jsm, top.config.hidden_size, cfg["device"], seed)
    ck = torch.load(OUT / f"best_seed{seed}.pt", map_location=cfg["device"], weights_only=False)
    head.load_state_dict(ck["head"]); top.load_state_dict(ck["top"], strict=False)
    top.eval(); head.eval()
    return top, head, rows, tok, ck


@torch.no_grad()
def _predict(jsm, S, top, head, rows, items, cfg):
    res = []
    for i in range(0, len(items), cfg["micro"]):
        mb = items[i:i + cfg["micro"]]
        out = S.forward_batch(jsm, top, head, rows, [b[0] for b in mb], [b[1] for b in mb], cfg["device"])
        for meta, ql in zip([b[0] for b in mb], out):
            res.append({q["question_id"]: dict(zip(q["option_ids"], torch.softmax(lg.float(), -1).tolist()))
                        for q, lg in zip(meta["questions"], ql)})
    return res


def stage_gate(cfg):
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    top, head, rows, tok, ck = _student(cfg, S, jsm, 0)
    val = [x for x in _items(cfg, jsm, S, tok, "val", with_targets=False) if x[3].startswith("rt-val-")]
    p = np.array([pr["q"]["true"] for pr in _predict(jsm, S, top, head, rows, val, cfg)])
    gold = json.load(open(DATA / "gold_rt_val.json"))
    y = np.array([gold[x[3]] for x in val], dtype=int)
    order = np.argsort(p, kind="mergesort"); ranks = np.empty(len(p)); i = 0
    while i < len(p):                                                     # average ranks for ties
        j = i
        while j + 1 < len(p) and p[order[j + 1]] == p[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    auroc = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
    g = {"arm": cfg["arm"], "seed": 0, "best_epoch": ck["epoch"], "val_kl": ck["val_kl"], "n": len(y),
         "auroc_rt_val": auroc, "threshold": 0.85, "PASS": bool(auroc >= 0.85)}
    json.dump(g, open(OUT / "gate.json", "w"), indent=1)
    log("GATE:", g)


def stage_predict(cfg):
    DATA, OUT, CACHE, jsm, S = setup(cfg)
    assert (OUT / "gate.json").exists(), "gate must be computed before any test prediction"
    sel = {}
    for seed in (0, 1):
        if not (OUT / f"best_seed{seed}.pt").exists():
            continue
        top, head, rows, tok, ck = _student(cfg, S, jsm, seed)
        d = OUT if seed == 0 else OUT / "seed1"
        d.mkdir(exist_ok=True)
        for name in ["val"] + EVAL_SETS:
            items = _items(cfg, jsm, S, tok, name, with_targets=False)
            preds = _predict(jsm, S, top, head, rows, items, cfg)
            with open(d / f"student_{name}.jsonl", "w") as f:
                for x, pr in zip(items, preds):
                    f.write(json.dumps({"pair_id": x[3], "probs": pr}) + "\n")
        sel[seed] = {"best_epoch": ck["epoch"], "val_kl": ck["val_kl"]}
    json.dump({"selected_T": 1, "depth": None, "seeds": sel}, open(OUT / "selection.json", "w"), indent=1)
    log("predict done", sel)


if __name__ == "__main__":
    stage, cfg = sys.argv[1], json.loads(sys.argv[2])
    {"cache": lambda: stage_cache(cfg), "train": lambda: stage_train(cfg, int(sys.argv[3])),
     "gate": lambda: stage_gate(cfg), "predict": lambda: stage_predict(cfg)}[stage]()
