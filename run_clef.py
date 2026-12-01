"""Phase 2: run Clef-flash over GROUNDBENCH. Resumable; appends one JSON line per case.

The judge schema (QUESTIONS) is pre-registered in groundbench/README.md and must not be tuned
against benchmark results. All four questions share ONE forward pass per case.

CPU note: this box has no native bf16 (Zen 2, AVX2). bf16 runs ~6x slower than fp32 here
(128.9 s vs 20.8 s per 522-token call), so we load in fp32 (bf16 weights upcast exactly).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

CLEF = "/root/models/clef-flash"
HERE = Path(__file__).resolve().parent

VERDICT_INSTRUCTIONS = (
    "A writer cited the source excerpt as evidence for the claim. Judge the claim against the source "
    "excerpt only (not background knowledge), at exactly the strength the claim states. Which verdict applies?"
)
QUESTIONS = {
    "verdict": {
        "type": "choice",
        "instructions": VERDICT_INSTRUCTIONS,
        "criteria": {
            "grounded": "The excerpt states the claim at the stated strength: every quantity, scope, qualifier "
                        "and attribution in the claim is supported by the excerpt.",
            "weakened": "The excerpt supports only a weaker or narrower version of the claim: the claim drops a "
                        "caveat or condition, broadens the scope, upgrades certainty or a quantifier, presents a "
                        "best case as typical, or attributes an aggregate result to one specific case.",
            "unsupported": "The excerpt does not address the claim: it neither supports it nor conflicts with it.",
            "contradicted": "The excerpt states something incompatible with the claim, such as the opposite "
                            "direction, a negation, or a conflicting value.",
        },
    },
    "supported_as_stated": {
        "type": "noul",
        "instructions": "Does the source excerpt support the claim exactly as stated, without any overstatement?",
    },
    "conflicts": {
        "type": "noul",
        "instructions": "Does the source excerpt state something that conflicts with the claim?",
    },
    "same_subject": {
        "type": "noul",
        "instructions": "Does the source excerpt discuss the specific subject, system or study that the claim is about?",
    },
}


def request_for(case):
    return {"model": "clef-flash", "state": {"claim": case["claim"], "source_excerpt": case["excerpt"]},
            "questions": QUESTIONS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(HERE / "groundbench/groundbench.jsonl"))
    ap.add_argument("--out", default=str(HERE / "results/clef_groundbench.jsonl"))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    sys.path.insert(0, CLEF)
    from joint_schema_model import load_release_model, systemone

    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    cases = [json.loads(l) for l in open(args.bench)]
    todo = [c for c in cases if c["id"] not in done][: args.limit]
    print(f"{len(done)} done, {len(todo)} to run", flush=True)

    t0 = time.time()
    model, processor = load_release_model(CLEF, device="cpu", dtype=torch.float32)
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)

    with out.open("a") as f:
        for k, case in enumerate(todo):
            t = time.time()
            resp = systemone(model, processor, request_for(case))
            dt = time.time() - t
            a = resp["answers"]
            row = {"id": case["id"], "label": case["label"],
                   "probs": a["verdict"]["probabilities"], "pred": a["verdict"]["choice"],
                   "p_supported_as_stated": a["supported_as_stated"]["noul"],
                   "p_conflicts": a["conflicts"]["noul"], "p_same_subject": a["same_subject"]["noul"],
                   "input_tokens": resp["usage"]["input_tokens"], "seconds": round(dt, 2)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{k + 1}/{len(todo)}] {case['id']} {case['label']:12s} -> {row['pred']:12s} "
                  f"p={a['verdict']['confidence']:.3f} {row['input_tokens']}tok {dt:.1f}s", flush=True)
    print(f"DONE in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
