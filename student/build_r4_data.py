"""Build the round-4 data dir (ROUND4_BRIEF.md §2). Pure json/numpy; no model needed.

Gate set G: every train-split RAGTruth response (with a DI request) from N_GATE source documents drawn from the
round-3 training pool's sources, stratified by task type (seeded). Those sources leave the training pool entirely
(response- and sentence-level items). Gold = RAGTruth labels (hallucinated iff any span label). Teacher labels are
reused unchanged for everything that stays in the pool.
Outputs: st_train (pool minus G sources), st_eval_gate + gold_gate.json (new), everything else copied from r3_dataset.
Usage: python build_r4_data.py <r3_dataset_dir> <dest_dir>
"""
import collections
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ragtruth"))
from di_adapter import build_request  # noqa: E402

N_GATE, SEED, K = 500, 20261009, 14000


def main(src, dest):
    src, dest = Path(src), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    R = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "ragtruth/raw/response.jsonl")}
    task = {json.loads(l)["source_id"]: json.loads(l)["task_type"] for l in open(ROOT / "ragtruth/raw/source_info.jsonl")}

    def source(pid):
        if pid.startswith("rt-sent-"):
            return R[pid.split("-")[2]]["source_id"]
        if pid.startswith("rt-"):
            return R[pid.split("-")[-1]]["source_id"]
        return None                                                     # arXiv claims: no RAGTruth source

    pool = [json.loads(l) for l in open(src / "st_train.jsonl")]
    srcs = sorted({source(r["pair_id"]) for r in pool} - {None})
    held = {r["source_id"] for r in R.values() if r["split"] == "test"}
    for name in ("platt", "val"):
        held |= {json.loads(l)["source_id"].split(":")[1] for l in open(ROOT / f"ragtruth/corpus/{name}.jsonl")}
    assert not set(srcs) & held, "pool overlaps a held-out source"
    # stratified draw: proportional allocation per task type (largest remainder), one seeded permutation per stratum
    by_task = collections.defaultdict(list)
    for s in srcs:
        by_task[task[s]].append(s)
    quota = {t: N_GATE * len(v) / len(srcs) for t, v in sorted(by_task.items())}
    alloc = {t: int(q) for t, q in quota.items()}
    for t in sorted(quota, key=lambda t: -(quota[t] - alloc[t]))[: N_GATE - sum(alloc.values())]:
        alloc[t] += 1
    rng = np.random.default_rng(SEED)
    gate_src = set()
    for t in sorted(by_task):
        v = sorted(by_task[t])
        gate_src |= {v[i] for i in rng.permutation(len(v))[: alloc[t]]}
    # gate items: ALL train-split responses of those sources that have a DI request (incl. ones never teacher-labelled)
    di = {}
    for f in ("di_resp_train.jsonl", "di_resp2a.jsonl", "di_resp2b.jsonl"):
        for r in map(json.loads, open(ROOT / "kaggle/dataset" / f)):
            di[r["pair_id"]] = r
    gate = sorted((pid for pid, r in di.items() if R[pid.split("-")[-1]]["source_id"] in gate_src),
                  key=lambda p: (R[p.split("-")[-1]]["source_id"], p))
    gold = {pid: int(bool(R[pid.split("-")[-1]]["labels"])) for pid in gate}
    train = [r for r in pool if source(r["pair_id"]) not in gate_src]
    assert not {source(r["pair_id"]) for r in train} & gate_src
    assert len(train) >= K, f"pool {len(train)} < K {K}"
    with open(dest / "st_train.jsonl", "w") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(dest / "st_eval_gate.jsonl", "w") as f:
        for pid in gate:
            f.write(json.dumps({"pair_id": pid, "request": build_request(di[pid])}, ensure_ascii=False) + "\n")
    json.dump(gold, open(dest / "gold_gate.json", "w"))
    json.dump({pid: R[pid.split("-")[-1]]["source_id"] for pid in gate}, open(dest / "gate_sources.json", "w"))
    for fn in ("st_val.jsonl", "st_eval_rt.jsonl", "st_eval_gb.jsonl", "st_eval_platt.jsonl", "gold_rt_val.json",
               "gold_platt.json", "joint_schema_model.py", "LICENSE-clef-joint_schema_model"):
        shutil.copy(src / fn, dest / fn)
    gt = collections.Counter(task[R[p.split("-")[-1]]["source_id"]] for p in gate)
    meta = {"n_gate_sources": len(gate_src), "gate_alloc_by_task": alloc, "n_gate": len(gate),
            "n_gate_hallucinated": sum(gold.values()), "gate_items_by_task": dict(gt),
            "n_pool_r3": len(pool), "n_pool_r4": len(train), "n_removed_from_pool": len(pool) - len(train), "K": K,
            "seed": SEED}
    json.dump(meta, open(dest / "r4_data_meta.json", "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
