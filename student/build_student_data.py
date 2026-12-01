"""Assemble S3 inputs from teacher outputs (run under /opt/clef-venv: needs run_clef -> torch).

Train targets = RECALIBRATED teacher (operator condition 3):
  verdict (clef schema)        -> frozen 4-class recal (teacher/recal_27b.json)
  q (DI RAGTruth schema)       -> frozen Platt recal  (teacher/platt_27b_ragtruth.json)
  supported_as_stated/conflicts/same_subject -> raw teacher (auxiliary; not evaluated)
Files: st_train (resp_train + sent_train + arxiv_train), st_val (RAGTruth val + GROUNDBENCH distill_dev),
       st_eval_rt (RAGTruth test 2,700), st_eval_gb (GROUNDBENCH all 412; dev/heldout split at scoring time).
Usage: python student/build_student_data.py <teacher_out_dir> <dest_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ragtruth"))
from run_clef import request_for  # noqa: E402
from di_adapter import build_request  # noqa: E402
from teacher.freeze_recal import apply  # noqa: E402

L = ["grounded", "weakened", "unsupported", "contradicted"]


def main(tdir, dest):
    tdir, dest = Path(tdir), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    th = np.array(json.load(open(ROOT / "teacher/recal_27b.json"))["theta"])
    pl = json.load(open(ROOT / "teacher/platt_27b_ragtruth.json"))

    def platt(p):
        z = np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1))
        return float(1 / (1 + np.exp(-(pl["a"] * z + pl["b"]))))

    def clef_targets(probs):  # probs = {question_id: {option: p}}
        v = apply(np.array([[probs["verdict"][k] for k in L]]), th)[0]
        tg = {"verdict": dict(zip(L, v.tolist()))}
        for q in ("supported_as_stated", "conflicts", "same_subject"):
            tg[q] = probs[q]
        return tg

    def di_targets(probs):
        p = platt(probs["q"]["true"])
        return {"q": {"true": p, "false": 1 - p}}

    def load_out(name):
        return {json.loads(l)["pair_id"]: json.loads(l) for l in open(tdir / name)}

    def corpus(name):
        return [json.loads(l) for l in open(ROOT / f"ragtruth/corpus/{name}.jsonl")]

    def di_src(name):
        return {json.loads(l)["pair_id"]: json.loads(l) for l in open(ROOT / f"kaggle/dataset/di_{name}.jsonl")}

    train, missing = [], 0
    rt_resp, src = load_out("t27_resp_train.jsonl"), di_src("resp_train")
    for pid, row in src.items():
        if pid in rt_resp:
            train.append({"pair_id": pid, "request": build_request(row), "targets": di_targets(rt_resp[pid]["probs"])})
        else:
            missing += 1
    for name, out in (("sent_train", "t27_sent_train.jsonl"), ("arxiv_train", "t27_arxiv_train.jsonl")):
        o = load_out(out)
        for c in corpus(name):
            if c["pair_id"] in o:
                train.append({"pair_id": c["pair_id"], "request": request_for({"claim": c["claim"], "excerpt": c["excerpt"]}),
                              "targets": clef_targets(o[c["pair_id"]]["probs"])})
            else:
                missing += 1
    val = []
    o, src = load_out("t27_val.jsonl"), di_src("val")
    for pid, row in src.items():
        val.append({"pair_id": pid, "request": build_request(row), "targets": di_targets(o[pid]["probs"])})
    bench = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "groundbench/groundbench.jsonl").open()}
    for t in map(json.loads, open(ROOT / "kaggle/out_v2/clef27_distill_dev.jsonl")):  # probe-B 27B dev outputs
        probs = {"verdict": t["probs"], **{q: {"true": t[f"p_{q}"], "false": 1 - t[f"p_{q}"]}
                                           for q in ("supported_as_stated", "conflicts", "same_subject")}}
        val.append({"pair_id": t["id"], "request": request_for(bench[t["id"]]), "targets": clef_targets(probs)})
    ev_rt = [{"pair_id": pid, "request": build_request(row)} for pid, row in di_src("rt_test").items()]
    ev_gb = [{"pair_id": c["id"], "request": request_for(c)} for c in sorted(bench.values(), key=lambda c: c["id"])]
    for name, rows in (("st_train", train), ("st_val", val), ("st_eval_rt", ev_rt), ("st_eval_gb", ev_gb)):
        with open(dest / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(rows))
    print("train pairs missing teacher output:", missing)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
