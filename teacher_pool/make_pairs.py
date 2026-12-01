"""Build (claim, source_excerpt) pairs for Phase 3 teacher labelling from the disjoint pool.

Labels come from the TEACHER (soft targets), so these pairs need coverage, not ground truth. Each pair
records the generator `kind` so the student's training mix can be audited against GROUNDBENCH's
class/transform mix. Programmatic, seeded, no LLM. Kinds (and the GROUNDBENCH class they mimic):
  sentence_in          a sentence of the abstract, excerpt intact                      (grounded-like)
  clause_trim          a sentence with a trailing qualifier clause removed             (drop_caveat-like)
  quantifier_up        hedge/quantifier upgraded (may->will, some->all, suggests->shows) (strengthen-like)
  upto_drop            "up to X" / "as much as X" -> "X"                               (best_case-like)
  scope_general        appends a generalising scope phrase                             (subset->population-like)
  number_shift         one number in the sentence materially changed                   (numeric_conflict-like)
  comparative_flip     higher<->lower, increases<->decreases, outperforms->underperforms (direction-like)
  sentence_removed     a sentence of the abstract, excerpt with that sentence deleted  (absent_detail-like)
  cross_abstract       a sentence from another same-field abstract                     (cross_source-like)
Usage: python3 make_pairs.py [n_pairs]  -> pairs.jsonl
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261003
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")

UP = [(r"\bmay\b", "will"), (r"\bmight\b", "will"), (r"\bsuggests?\b", "proves"),
      (r"\bindicates?\b", "demonstrates"), (r"\bsome\b", "all"), (r"\bmost\b", "all"), (r"\boften\b", "always"),
      (r"\bcompetitive with\b", "superior to"), (r"\bcomparable to\b", "better than"),
      (r"\bimproves?\b", "dramatically improves"), (r"\breduces?\b", "eliminates"), (r"\bpotentially\b", "")]
FLIP = [("higher", "lower"), ("lower", "higher"), ("increases", "decreases"), ("decreases", "increases"),
        ("increase", "decrease"), ("decrease", "increase"), ("outperforms", "underperforms"),
        ("better", "worse"), ("worse", "better"), ("faster", "slower"), ("slower", "faster"),
        ("more", "less"), ("fewer", "more"), ("improves", "degrades"), ("reduces", "increases")]
SCOPE = [" across all settings", " in general", " regardless of the setting", " for all such systems",
         " in every case studied and beyond"]
TRAIL = re.compile(r",\s*(?:in|under|for|when|with|at|on|given|provided|assuming|if)\b[^,;]*([.!?])$")


def sentences(a):
    return [s.strip() for s in SENT.split(a) if 8 <= len(s.split()) <= 45]


KINDS = {"sentence_in": 16, "clause_trim": 10, "quantifier_up": 12, "upto_drop": 4, "scope_general": 8,
         "number_shift": 10, "comparative_flip": 12, "sentence_removed": 16, "cross_abstract": 12}


def apply(k, s, r, a, rng, pool_by_field):
    claim, excerpt = None, a
    if k == "sentence_in":
        claim = s
    elif k == "clause_trim":
        m = TRAIL.search(s)
        claim = TRAIL.sub(r"\1", s) if m and len(s.split()) - len(m.group(0).split()) >= 8 else None
    elif k == "quantifier_up":
        hits = [(p, q) for p, q in UP if re.search(p, s)]
        if hits:
            p, q = rng.choice(hits)
            claim = re.sub(r"\s{2,}", " ", re.sub(p, q, s, count=1))
    elif k == "upto_drop":
        c = re.sub(r"\b(up to|as much as|as high as|at most)\s+(?=[\d~≈])", "", s, count=1)
        claim = c if c != s else None
    elif k == "scope_general":
        claim = s[:-1] + rng.choice(SCOPE) + s[-1] if s[-1] in ".!?" else None
    elif k == "number_shift":
        nums = [m for m in re.finditer(r"(?<![\w.$])(\d+(?:\.\d+)?)(?![\w.$])", s)
                if not (1900 <= float(m.group(1)) <= 2100) and float(m.group(1)) >= 2]
        if nums:
            m = rng.choice(nums)
            v = float(m.group(1))
            nv = v * rng.choice([0.4, 0.5, 2.0, 3.0])
            dec = len(m.group(1).split(".")[1]) if "." in m.group(1) else 0
            claim = s[:m.start()] + f"{nv:.{dec}f}" + s[m.end():]
    elif k == "comparative_flip":
        hits = [(p, q) for p, q in FLIP if re.search(rf"\b{p}\b", s)]
        if hits:
            p, q = rng.choice(hits)
            claim = re.sub(rf"\b{p}\b", q, s, count=1)
    elif k == "sentence_removed":
        excerpt = " ".join(x.strip() for x in SENT.split(a) if x.strip() != s)
        claim = s if excerpt != a else None
    elif k == "cross_abstract":
        o = rng.choice([o for o in pool_by_field[r["field"]] if o["arxiv_id"] != r["arxiv_id"]])
        os_ = sentences(o["abstract"])
        claim = rng.choice(os_) if os_ else None
    if claim and claim != a:
        return {"claim": claim, "excerpt": excerpt, "kind": k, "source_id": f"arxiv:{r['arxiv_id']}",
                "base_sentence": None if k == "cross_abstract" else s}
    return None


def make(r, k, rng, pool_by_field):
    ss = sentences(r["abstract"])
    if len(ss) < 3:
        return None
    rng.shuffle(ss)
    for s in ss:
        p = apply(k, s, r, r["abstract"], rng, pool_by_field)
        if p:
            return p
    return None


def main(n=10000):
    rows = [json.loads(l) for l in (HERE / "pool_abstracts.jsonl").open()]
    rows = [r for r in rows if r["abstract"].count("$") <= 2]  # GROUNDBENCH sources are prose, not formulae
    for r in rows:
        r["field"] = r["categories"][0].split(".")[0] if r["categories"] else "other"
    by_field = defaultdict(list)
    for r in rows:
        by_field[r["field"]].append(r)
    rng = random.Random(SEED)
    rng.shuffle(rows)
    out, used, have = [], Counter(), Counter()
    for r in rows * 3:  # at most 2 pairs per abstract
        if len(out) >= n:
            break
        if used[r["arxiv_id"]] >= 2:
            continue
        tot = sum(KINDS.values())
        deficit = {k: KINDS[k] / tot * n - have[k] for k in KINDS}
        p = None
        for k in sorted(deficit, key=deficit.get, reverse=True)[:4]:  # neediest kinds first
            p = make(r, k, rng, by_field)
            if p:
                break
        if p:
            have[p["kind"]] += 1
            used[r["arxiv_id"]] += 1
            p["pair_id"] = f"tp-{len(out):05d}"
            out.append(p)
    with (HERE / "pairs.jsonl").open("w") as f:
        for p in out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(len(out), "pairs from", len(used), "abstracts;", dict(Counter(p["kind"] for p in out)))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10000)
