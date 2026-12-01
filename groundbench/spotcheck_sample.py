"""Draw the 30-case blind label audit sample (seeded). Writes spotcheck_blind.jsonl (labels hidden)
and spotcheck_key.jsonl (labels + transforms, for adjudication after blind labelling)."""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
cases = [json.loads(l) for l in (HERE / "groundbench.jsonl").open()]
synth = sorted((c for c in cases if c["subset"] == "synthetic"), key=lambda c: c["id"])
sample = random.Random(20261003).sample(synth, 30)
with (HERE / "spotcheck_blind.jsonl").open("w") as f:
    for i, c in enumerate(sample):
        f.write(json.dumps({"n": i, "claim": c["claim"], "source_excerpt": c["excerpt"]}, ensure_ascii=False) + "\n")
with (HERE / "spotcheck_key.jsonl").open("w") as f:
    for i, c in enumerate(sample):
        f.write(json.dumps({"n": i, "id": c["id"], "label": c["label"], "transform": c["transform"],
                            "rationale": c["rationale"]}, ensure_ascii=False) + "\n")
print("sampled", len(sample))
