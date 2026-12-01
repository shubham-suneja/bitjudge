"""Phase 3 distillation corpus (PHASE3_PREREG.md §3), public-first. Deterministic (seed 20261003).

RAGTruth TRAIN only ("good" quality). Source documents are partitioned BEFORE sampling into:
  platt  (100 sources)   -> 300 responses: fit the binary-question Platt recal for the teacher
  val    (100 sources)   -> 300 responses: student model selection (temperature), never trained on
  train  (rest)          -> 5,000 responses (response-level, DI binary question)
                            3,500 response SENTENCES vs their source (4-way verdict schema)
plus 1,500 arXiv-pool claims (teacher_pool/pairs.jsonl; public abstracts, programmatic edits) for weakened coverage.
RAGTruth TEST sources never appear (asserted). Outputs ragtruth/corpus/*.jsonl.
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED = 20261003
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


def context_text(s):
    """Source context as the judge sees it (same rendering for teacher and student)."""
    si = s["source_info"]
    if s["task_type"] == "QA":
        return f"Question: {si['question']}\n\nPassages:\n{si['passages'].strip()}"
    if s["task_type"] == "Data2txt":
        return json.dumps(si, ensure_ascii=False)
    return si  # Summary: the article text


def main():
    R = [json.loads(l) for l in (HERE / "raw/response.jsonl").open()]
    S = {json.loads(l)["source_id"]: json.loads(l) for l in (HERE / "raw/source_info.jsonl").open()}
    test_src = {r["source_id"] for r in R if r["split"] == "test"}
    train = [r for r in R if r["split"] == "train" and r["quality"] == "good"]
    assert not ({r["source_id"] for r in train} & test_src)
    rng = random.Random(SEED)
    by_task = defaultdict(list)
    for sid in sorted({r["source_id"] for r in train}):
        by_task[S[sid]["task_type"]].append(sid)
    part = {}
    for task, sids in sorted(by_task.items()):
        rng.shuffle(sids)
        for i, sid in enumerate(sids):  # ~33/34 sources per task each for platt and val
            part[sid] = "platt" if i < 34 else ("val" if i < 68 else "train")
    pools = defaultdict(list)
    for r in train:
        pools[part[r["source_id"]]].append(r)

    def resp_row(r, kind):
        s = S[r["source_id"]]
        return {"pair_id": f"rt-{kind}-{r['id']}", "kind": kind, "task_type": s["task_type"],
                "source_id": f"ragtruth:{r['source_id']}", "response_id": r["id"], "model": r["model"],
                "context": context_text(s), "response": r["response"],
                "gold_hallucinated": bool(r["labels"])}  # gold kept for audit/val only; training uses teacher

    def strat(rs, n):
        t = defaultdict(list)
        for r in rs:
            t[S[r["source_id"]]["task_type"]].append(r)
        out = []
        for task in sorted(t):
            rr = sorted(t[task], key=lambda r: int(r["id"]))
            rng.shuffle(rr)
            out += rr[: n // len(t)]
        return out

    out = {"platt": [resp_row(r, "platt") for r in strat(pools["platt"], 300)],
           "val": [resp_row(r, "val") for r in strat(pools["val"], 300)],
           "resp_train": [resp_row(r, "resp") for r in strat(pools["train"], 5000)]}
    # sentence-level claims from TRAIN-partition responses (any response, incl. those above)
    sents = []
    for r in sorted(pools["train"], key=lambda r: int(r["id"])):
        for k, snt in enumerate(SENT.split(r["response"].strip())):
            if 8 <= len(snt.split()) <= 45:
                sents.append((r, k, snt.strip()))
    rng.shuffle(sents)
    seen_resp = Counter()
    claims = []
    for r, k, snt in sents:
        if len(claims) >= 3500:
            break
        if seen_resp[r["id"]] >= 1:  # at most one sentence per response -> diversity
            continue
        seen_resp[r["id"]] += 1
        s = S[r["source_id"]]
        # gold: does any annotated hallucination span overlap this sentence? (audit only)
        start = r["response"].find(snt)
        hit = any(l["start"] < start + len(snt) and l["end"] > start for l in r["labels"]) if start >= 0 else None
        claims.append({"pair_id": f"rt-sent-{r['id']}-{k}", "kind": "sent", "task_type": s["task_type"],
                       "source_id": f"ragtruth:{r['source_id']}", "response_id": r["id"],
                       "claim": snt, "excerpt": context_text(s), "gold_span_overlap": hit})
    out["sent_train"] = claims
    # arXiv pool slice: stratified by generator kind, weakened-like kinds up-weighted
    pool = [json.loads(l) for l in (ROOT / "teacher_pool/pairs.jsonl").open()]
    want = {"clause_trim": 300, "quantifier_up": 300, "scope_general": 250, "upto_drop": 100, "number_shift": 150,
            "comparative_flip": 150, "sentence_in": 150, "sentence_removed": 100}
    bykind = defaultdict(list)
    for p in pool:
        bykind[p["kind"]].append(p)
    arx = []
    for k, n in want.items():
        xs = sorted(bykind[k], key=lambda p: p["pair_id"])
        rng.shuffle(xs)
        arx += [{**p, "kind": f"arxiv_{p['kind']}"} for p in xs[:n]]
    out["arxiv_train"] = arx
    (HERE / "corpus").mkdir(exist_ok=True)
    for name, rows in out.items():
        with (HERE / f"corpus/{name}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name:12s} {len(rows):5d}", dict(Counter(r.get("task_type", r["kind"]) for r in rows)))
    # disjointness assertions
    parts = {k: {r["source_id"] for r in v} for k, v in out.items() if k != "arxiv_train"}
    assert not (parts["platt"] & parts["val"]) and not (parts["platt"] & (parts["resp_train"] | parts["sent_train"]))
    assert not (parts["val"] & (parts["resp_train"] | parts["sent_train"]))
    assert not ({s.split(":")[1] for v in parts.values() for s in v} & test_src)
    print("disjointness OK; teacher calls needed:",
          sum(len(v) for v in out.values()), "(+ RAGTruth test 2,700 x 2 models)")


if __name__ == "__main__":
    main()
