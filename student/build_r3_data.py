"""Build the round-3 training data dir (FOLLOWUP_R3_BRIEF §1–2). Run under /opt/clef-venv (imports run_clef -> torch).

st_train.jsonl = round-2 st_train (9,998: 4,998 DI + 3,500 RAGTruth sentences + 1,500 arXiv claims)
               + every new DI response with a 27B label from t27_resp2a/b (<= 8,740), targets = FROZEN Platt.
Everything else (st_val, st_eval_*, gold_*, joint_schema_model.py) is copied unchanged from kaggle/r2_dataset.
Usage: python build_r3_data.py <labels_dir_a> <labels_dir_b> <dest_dir>
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ragtruth"))
from di_adapter import build_request  # noqa: E402


def main(la, lb, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    pl = json.load(open(ROOT / "teacher/platt_27b_ragtruth.json"))

    def platt(p):
        z = np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1))
        return float(1 / (1 + np.exp(-(pl["a"] * z + pl["b"]))))

    src = {}
    for f in ("di_resp2a.jsonl", "di_resp2b.jsonl"):
        for r in map(json.loads, open(ROOT / "kaggle/dataset" / f)):
            src[r["pair_id"]] = r
    lab = {}
    for d, f in ((la, "t27_resp2a.jsonl"), (lb, "t27_resp2b.jsonl")):
        p = Path(d) / f
        if p.exists():
            for r in map(json.loads, open(p)):
                lab[r["pair_id"]] = r["probs"]["q"]["true"]
    base = [json.loads(l) for l in open(ROOT / "kaggle/r2_dataset/st_train.jsonl")]
    new = []
    for pid in sorted(lab):
        p = platt(lab[pid])
        new.append({"pair_id": pid, "request": build_request(src[pid]), "targets": {"q": {"true": p, "false": 1 - p}}})
    ids = [r["pair_id"] for r in base + new]
    assert len(ids) == len(set(ids)), "duplicate pair ids"
    # disjointness: no new item from a platt/val/test source (re-checked against raw data)
    R = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "ragtruth/raw/response.jsonl")}
    bad_src = {r["source_id"] for r in R.values() if r["split"] == "test"}
    for name in ("platt", "val"):
        bad_src |= {json.loads(l)["source_id"].split(":")[1] for l in open(ROOT / f"ragtruth/corpus/{name}.jsonl")}
    assert not any(R[pid.split("-")[-1]]["source_id"] in bad_src for pid in lab), "leakage: new item from a held-out source"
    with open(dest / "st_train.jsonl", "w") as f:
        for r in base + new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for fn in ("st_val.jsonl", "st_eval_rt.jsonl", "st_eval_gb.jsonl", "st_eval_platt.jsonl", "gold_rt_val.json",
               "gold_platt.json", "joint_schema_model.py", "LICENSE-clef-joint_schema_model"):
        shutil.copy(ROOT / "kaggle/r2_dataset" / fn, dest / fn)
    meta = {"n_base": len(base), "n_new_di": len(new), "n_new_missing_label": len(src) - len(new),
            "n_train_pool": len(base) + len(new), "K": 16000}
    json.dump(meta, open(dest / "r3_data_meta.json", "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main(*sys.argv[1:4])
