"""Assemble GROUNDBENCH from authored specs + the real seed set. Deterministic (SEED fixed).

Inputs : specs/batch*.jsonl (synthetic arXiv), specs/local.jsonl (synthetic, own result docs),
         real_seed.py (hand-labelled real claims), sources/abstracts.jsonl
Output : groundbench.jsonl  (one case per line, shuffled, stable case ids)
         sources.jsonl      (one row per source document: id, domain, split)

Splits are assigned per SOURCE DOCUMENT (never per case) before any model is run, so Phase 3's
held-out evaluation cannot leak an excerpt or a claim between distillation-dev and test.
"""
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import real_seed

HERE = Path(__file__).resolve().parent
SEED = 20261003
N_CROSS_SOURCE = 30          # programmatic unsupported/cross_source cases
TEST_FRACTION = 0.6          # fraction of source documents in heldout_test

DOMAIN = {  # arXiv primary category -> coarse domain (cross_source pairs stay within a domain)
    "Hardware Architecture (cs.AR)": "hardware",
    "Signal Processing (eess.SP)": "signal",
    "Computation and Language (cs.CL)": "ml-nlp", "Artificial Intelligence (cs.AI)": "ml-nlp",
    "Machine Learning (cs.LG)": "ml-nlp", "Machine Learning (stat.ML)": "ml-nlp",
    "Neurons and Cognition (q-bio.NC)": "neuro", "Biological Physics (physics.bio-ph)": "neuro",
    "Populations and Evolution (q-bio.PE)": "pop-epi", "Probability (math.PR)": "pop-epi",
    "Dynamical Systems (math.DS)": "pop-epi",
    "Atmospheric and Oceanic Physics (physics.ao-ph)": "climate",
    "Applications (stat.AP)": "stats", "Methodology (stat.ME)": "stats",
    "Physics and Society (physics.soc-ph)": "stats",
}
VALID = {
    "grounded": {"verbatim_lift", "paraphrase", "numeric_rounding", "synthesis"},
    "weakened": {"drop_caveat", "strengthen_quantifier", "aggregate_to_specific", "subset_to_population",
                 "best_case_as_typical", "correlation_to_causation"},
    "contradicted": {"negation", "direction_reversal", "numeric_conflict", "entity_swap"},
    "unsupported": {"absent_detail", "cross_source"},
}


def split_of(source_id):
    h = int(hashlib.sha256(f"{SEED}:{source_id}".encode()).hexdigest(), 16)
    return "heldout_test" if (h % 1000) / 1000 < TEST_FRACTION else "distill_dev"


def load():
    abstracts = {json.loads(l)["arxiv_id"]: json.loads(l) for l in (HERE / "sources/abstracts.jsonl").open()}
    # claims dropped at human review for label ambiguity (reasons recorded in the file)
    excluded = {(e["source_id"], e["claim"]) for e in json.load((HERE / "specs/exclusions.json").open())}
    sources, cases = {}, []
    for p in sorted((HERE / "specs").glob("batch*.jsonl")) + [HERE / "specs/local.jsonl"]:
        for line in p.open():
            spec = json.loads(line)
            if not spec.get("suitable"):
                continue
            sid = spec["source_id"]
            if sid.startswith("arxiv:"):
                a = abstracts[sid[6:]]
                excerpt, domain, ref = a["abstract"], DOMAIN.get(a["primary"], "other"), a["title"]
            else:
                excerpt, domain, ref = spec["excerpt"], "own-results", spec["file"]
                assert excerpt in (HERE.parent.parent / spec["file"]).read_text(), f"{sid} excerpt not verbatim"
            sources[sid] = {"source_id": sid, "domain": domain, "ref": ref, "excerpt": excerpt, "origin": "synthetic"}
            for c in spec["claims"]:
                assert c["transform"] in VALID[c["label"]], (sid, c)
                if (sid, c["claim"]) in excluded:
                    continue
                cases.append({"source_id": sid, "excerpt_source_id": sid, "claim": c["claim"], "excerpt": excerpt,
                              "label": c["label"], "transform": c["transform"], "subset": "synthetic",
                              "domain": domain, "rationale": c.get("rationale", ""), "label_confidence": "high"})
    for r in real_seed.build():
        sid = r["source_id"]
        sources.setdefault(sid, {"source_id": sid, "domain": "hardware-real", "ref": sid, "origin": "real"})
        assert r["transform"] in VALID[r["label"]], r
        cases.append({"source_id": sid, "excerpt_source_id": sid, "claim": r["claim"], "excerpt": r["excerpt"],
                      "label": r["label"], "transform": r["transform"], "subset": "real",
                      "domain": "hardware-real", "rationale": r["note"], "origin": r["origin"],
                      "label_confidence": r["label_confidence"], "real_id": r["real_id"],
                      "excerpt_key": r["excerpt_key"]})
    return sources, cases


def add_cross_source(sources, cases, rng):
    for s in sources.values():
        s["split"] = split_of(s["source_id"])
    pool = defaultdict(list)  # (domain, split) -> synthetic source ids
    for s in sources.values():
        if s["origin"] == "synthetic":
            pool[(s["domain"], s["split"])].append(s["source_id"])
    grounded = [c for c in cases if c["subset"] == "synthetic" and c["label"] == "grounded"
                and len(pool[(c["domain"], sources[c["source_id"]]["split"])]) > 1]
    # Sample per source with an independent per-source draw, so adding/removing other sources never
    # changes which cross_source pairs an existing source gets.
    out = []
    frac = N_CROSS_SOURCE / max(len(grounded), 1)
    for c in sorted(grounded, key=lambda c: (c["source_id"], c["claim"])):
        r = random.Random(f"{SEED}:{c['source_id']}:{c['claim']}")
        if r.random() >= frac:
            continue
        others = sorted(x for x in pool[(c["domain"], sources[c["source_id"]]["split"])] if x != c["source_id"])
        b = r.choice(others)
        out.append({**c, "excerpt_source_id": b, "excerpt": sources[b]["excerpt"], "label": "unsupported",
                    "transform": "cross_source",
                    "rationale": f"grounded claim from {c['source_id']} paired with excerpt of {b} (same domain)"})
    return out


def main():
    rng = random.Random(SEED)
    sources, cases = load()
    cases += add_cross_source(sources, cases, rng)
    for c in cases:
        c["split"] = sources[c["excerpt_source_id"]]["split"]
        assert sources[c["source_id"]]["split"] == c["split"]
    # Content-addressed ids: stable across rebuilds, so results stay attached to the exact case text.
    for c in cases:
        h = hashlib.sha256(f"{c['source_id']}|{c['excerpt_source_id']}|{c['claim']}".encode()).hexdigest()
        c["id"] = f"gb-{h[:10]}"
    assert len({c["id"] for c in cases}) == len(cases), "id collision / duplicate case"
    rng.shuffle(cases)
    with (HERE / "groundbench.jsonl").open("w") as f:
        for c in cases:
            c = {"id": c.pop("id"), **c}
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (HERE / "sources.jsonl").open("w") as f:
        for s in sorted(sources.values(), key=lambda s: s["source_id"]):
            f.write(json.dumps({k: v for k, v in s.items() if k != "excerpt"}, ensure_ascii=False) + "\n")
    print(f"{len(cases)} cases from {len(sources)} sources")
    print("label   ", dict(Counter(c["label"] for c in cases)))
    print("subset  ", dict(Counter((c["subset"], c["label"]) for c in cases)))
    print("split   ", dict(Counter(c["split"] for c in cases)), "sources:", dict(Counter(s["split"] for s in sources.values())))
    print("domain  ", dict(Counter(c["domain"] for c in cases)))
    print("transform", dict(sorted(Counter(c["transform"] for c in cases).items())))


if __name__ == "__main__":
    main()
