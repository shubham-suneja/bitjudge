"""Generator-artifact probe (pre-registered in README): can shallow models predict labels?

Probes, all logistic regression, 5-fold GroupKFold by source document (no source in train+test):
  A. claim-only bag of words (uni+bigram)   -> labels should NOT be inferable without the excerpt
  B. shallow pair features (length, overlap with excerpt, novel numbers, negation/quantifier words)
  C. A + B combined
Flags (pre-registered): A >= 0.45 accuracy, or B/C >= 0.60 accuracy -> generator artifacts.
"""
import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
TOK = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
NEG = {"not", "no", "never", "none", "neither", "nor", "fails", "fail", "without", "cannot", "rather"}
QUANT = {"all", "every", "always", "any", "fully", "entirely", "guarantee", "guarantees", "proves", "establish",
         "establishes", "conclusively", "generally", "universally", "typically", "regardless", "whatever", "cause",
         "causes", "drives", "dramatically", "eliminates"}


def feats(c):
    ct, et = TOK.findall(c["claim"].lower()), set(TOK.findall(c["excerpt"].lower()))
    nums = [t for t in ct if any(ch.isdigit() for ch in t)]
    content = [t for t in ct if len(t) > 3]
    bigr = list(zip(ct, ct[1:]))
    ex_list = TOK.findall(c["excerpt"].lower())
    ebig = set(zip(ex_list, ex_list[1:]))
    return [len(ct), np.mean([t in et for t in ct]) if ct else 0, np.mean([t in et for t in content]) if content else 0,
            np.mean([b in ebig for b in bigr]) if bigr else 0, len(nums),
            sum(n not in et for n in nums), sum(t in NEG for t in ct), sum(t in QUANT for t in ct)]


def run(name, X, y, groups, oof=None):
    preds = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = LogisticRegression(max_iter=4000, C=1.0)
        m.fit(X[tr], y[tr])
        preds[te] = m.predict(X[te])
    acc, mf1 = accuracy_score(y, preds), f1_score(y, preds, average="macro")
    print(f"{name:34s} acc={acc:.3f} macroF1={mf1:.3f}")
    if oof is not None:
        oof.extend(preds.tolist())
    return acc, mf1


def main(subset="synthetic"):
    cases = [json.loads(l) for l in (HERE / "groundbench.jsonl").open()]
    cases = [c for c in cases if subset == "all" or c["subset"] == subset]
    y = np.array([c["label"] for c in cases])
    groups = np.array([c["excerpt_source_id"] for c in cases])
    majority = max(np.mean(y == k) for k in set(y))
    print(f"[{subset}] n={len(cases)}  majority-class acc={majority:.3f}")
    bow = CountVectorizer(ngram_range=(1, 2), min_df=2).fit_transform([c["claim"] for c in cases])
    shallow = StandardScaler().fit_transform(np.array([feats(c) for c in cases]))
    oof = []
    res = {"majority": majority,
           "A_claim_only_bow": run("A claim-only bag-of-words", bow.tocsr(), y, groups),
           "B_shallow_pair_features": run("B shallow pair features", shallow, y, groups),
           "C_bow_plus_shallow": run("C A+B", hstack([bow, csr_matrix(shallow)]).tocsr(), y, groups, oof)}
    if subset == "synthetic":  # out-of-fold probe-C predictions define the pre-registered artifact-hard subset
        with (HERE / "artifact_probe_oof.jsonl").open("w") as f:
            for c, p in zip(cases, oof):
                f.write(json.dumps({"id": c["id"], "probe_c_pred": p, "probe_c_correct": p == c["label"]}) + "\n")
    flags = []
    if res["A_claim_only_bow"][0] >= 0.45:
        flags.append("claim-only probe >= 0.45")
    if max(res["B_shallow_pair_features"][0], res["C_bow_plus_shallow"][0]) >= 0.60:
        flags.append("shallow probe >= 0.60")
    print("FLAGS:", flags or "none")
    return res, flags


if __name__ == "__main__":
    import sys
    out = {s: main(s) for s in (sys.argv[1:] or ["synthetic"])}
    (HERE / "artifact_probe.json").write_text(json.dumps(out, indent=1, default=float))
