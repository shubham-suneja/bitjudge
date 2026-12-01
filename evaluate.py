"""Score a judge's GROUNDBENCH predictions with the pre-registered metrics (groundbench/README.md).

Usage: python3 evaluate.py results/clef_groundbench.jsonl [--json results/clef_metrics.json]
Prediction rows need: id, probs {label: p}. CIs: cluster bootstrap over source documents.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = ["grounded", "weakened", "unsupported", "contradicted"]
N_BINS = 15
N_BOOT = 2000
SEED = 20261003


def load(pred_path):
    bench = {json.loads(l)["id"]: json.loads(l) for l in (HERE / "groundbench/groundbench.jsonl").open()}
    preds = [p for p in map(json.loads, open(pred_path)) if p["id"] in bench]  # drop stale/excluded ids
    rows = []
    for p in preds:
        c = bench[p["id"]]
        rows.append({**c, "P": np.array([p["probs"][k] for k in LABELS], dtype=float), "pred_row": p})
    return rows, bench


def arrays(rows):
    P = np.stack([r["P"] for r in rows])
    P = P / P.sum(1, keepdims=True)  # API rounds to 4 dp
    y = np.array([LABELS.index(r["label"]) for r in rows])
    return P, y


def ece(P, y, n_bins=N_BINS):
    conf, pred = P.max(1), P.argmax(1)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    e, table = 0.0, []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            acc, cf = (pred[m] == y[m]).mean(), conf[m].mean()
            e += m.mean() * abs(acc - cf)
            table.append({"bin": f"{b / n_bins:.3f}-{(b + 1) / n_bins:.3f}", "n": int(m.sum()),
                          "mean_conf": round(float(cf), 4), "accuracy": round(float(acc), 4)})
    return float(e), table


def brier(P, y):
    Y = np.eye(len(LABELS))[y]
    return float(((P - Y) ** 2).sum(1).mean())


def nll(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())


def prf(P, y):
    pred = P.argmax(1)
    out = {}
    for k, lab in enumerate(LABELS):
        tp = ((pred == k) & (y == k)).sum()
        p = tp / max((pred == k).sum(), 1)
        r = tp / max((y == k).sum(), 1)
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[lab] = {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f), 4),
                    "support": int((y == k).sum()), "predicted": int((pred == k).sum())}
    return out


def auroc(score, pos):
    pos, score = np.asarray(pos, bool), np.asarray(score, float)
    if pos.all() or (~pos).all():
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    for s in np.unique(score):  # average ties
        m = score == s
        ranks[m] = ranks[m].mean()
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def core(P, y):
    pred = P.argmax(1)
    f1s = prf(P, y)
    present = [lab for lab in LABELS if f1s[lab]["support"] > 0]
    e, _ = ece(P, y)
    return {"n": int(len(y)), "accuracy": float((pred == y).mean()),
            "macro_f1": float(np.mean([f1s[lab]["f1"] for lab in present])),
            "ece": e, "brier": brier(P, y), "nll": nll(P, y), "mean_confidence": float(P.max(1).mean())}


def bootstrap(rows, fn, n=N_BOOT):
    """Cluster bootstrap: resample source documents (excerpt_source_id) with replacement."""
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["excerpt_source_id"]].append(i)
    keys = sorted(groups)
    P, y = arrays(rows)
    stats = []
    for _ in range(n):
        idx = np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        stats.append(fn(P[idx], y[idx]))
    out = {}
    for k in stats[0]:
        v = np.array([s[k] for s in stats], dtype=float)
        out[k] = [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]
    return out


def selective(P, y, coverages=(1.0, 0.8, 0.5)):
    conf, ok = P.max(1), P.argmax(1) == y
    order = np.argsort(-conf)
    out = {}
    for c in coverages:
        k = max(1, int(round(c * len(y))))
        out[f"acc@{int(c * 100)}%"] = round(float(ok[order[:k]].mean()), 4)
    # area under the risk-coverage curve (lower is better)
    risks = np.cumsum(~ok[order]) / np.arange(1, len(y) + 1)
    out["aurc"] = round(float(risks.mean()), 4)
    return out


def hierarchical_rule(rows):
    """Secondary (pre-registered): decide from the three noul answers."""
    out = []
    for r in rows:
        p = r["pred_row"]
        if p["p_conflicts"] >= 0.5:
            out.append("contradicted")
        elif p["p_supported_as_stated"] >= 0.5:
            out.append("grounded")
        elif p["p_same_subject"] >= 0.5:
            out.append("weakened")
        else:
            out.append("unsupported")
    return out


def fit_temperature(P, y):
    logits = np.log(np.clip(P, 1e-12, 1))
    best = (None, 1e9)
    for T in np.exp(np.linspace(np.log(0.25), np.log(8), 400)):
        Q = np.exp(logits / T)
        Q /= Q.sum(1, keepdims=True)
        v = nll(Q, y)
        if v < best[1]:
            best = (T, v)
    return float(best[0])


def scaled(P, T):
    Q = np.exp(np.log(np.clip(P, 1e-12, 1)) / T)
    return Q / Q.sum(1, keepdims=True)


def breakdown(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key] if not callable(key) else key(r)].append(r)
    out = {}
    for g, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        P, y = arrays(rs)
        pred = P.argmax(1)
        out[str(g)] = {"n": len(rs), "accuracy": round(float((pred == y).mean()), 4),
                       "mean_conf": round(float(P.max(1).mean()), 4),
                       "mean_p_true": round(float(P[np.arange(len(y)), y].mean()), 4),
                       "predicted": dict(Counter(LABELS[i] for i in pred))}
    return out


def confusion(P, y):
    pred = P.argmax(1)
    return {LABELS[i]: {LABELS[j]: int(((y == i) & (pred == j)).sum()) for j in range(4)} for i in range(4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rows, bench = load(args.preds)
    P, y = arrays(rows)
    rep = {"n_scored": len(rows), "n_bench": len(bench)}
    rep["overall"] = core(P, y)
    rep["overall_ci95"] = bootstrap(rows, core)
    rep["per_class"] = prf(P, y)
    rep["confusion"] = confusion(P, y)
    rep["reliability"] = ece(P, y)[1]
    rep["selective"] = selective(P, y)
    rep["auroc_flag_problem"] = auroc(1 - P[:, 0], y != 0)    # P(not grounded) separates problems
    rep["auroc_weakened_vs_grounded"] = auroc(
        P[np.isin(y, [0, 1])][:, 1], y[np.isin(y, [0, 1])] == 1)
    rep["majority_baseline_acc"] = float(max(Counter(y).values()) / len(y))
    for name, sel in [("synthetic", lambda r: r["subset"] == "synthetic"), ("real", lambda r: r["subset"] == "real"),
                      ("real_high_conf", lambda r: r["subset"] == "real" and r["label_confidence"] == "high"),
                      ("heldout_test", lambda r: r["split"] == "heldout_test"),
                      ("distill_dev", lambda r: r["split"] == "distill_dev")]:
        rs = [r for r in rows if sel(r)]
        if rs:
            Ps, ys = arrays(rs)
            rep[f"subset:{name}"] = {**core(Ps, ys), "per_class": prf(Ps, ys)}
    # pre-registered addendum (written after the artifact probe flagged, before any Clef output was read)
    oof_path = HERE / "groundbench/artifact_probe_oof.jsonl"
    if oof_path.exists():
        oof = {o["id"]: o for o in map(json.loads, oof_path.open())}
        for name, want in [("artifact_hard", False), ("artifact_easy", True)]:
            rs = [r for r in rows if r["id"] in oof and oof[r["id"]]["probe_c_correct"] == want]
            if rs:
                Ps, ys = arrays(rs)
                rep[f"subset:{name}"] = {**core(Ps, ys), "per_class": prf(Ps, ys),
                                         "probe_c_acc_same_cases": float(np.mean(
                                             [oof[r["id"]]["probe_c_pred"] == r["label"] for r in rs]))}
    # sensitivity (decided after the blind audit flagged drop_caveat, before Clef output was read)
    rs = [r for r in rows if r["transform"] != "drop_caveat"]
    Ps, ys = arrays(rs)
    rep["subset:without_drop_caveat"] = {**core(Ps, ys), "per_class": prf(Ps, ys)}
    import re
    tell = re.compile(r"\b(all|every|always|any|fully|entirely|guarantee[sd]?|proves?|establish(es)?|conclusively|"
                      r"generally|general|universally|typically|regardless|whatever|cause[sd]?|drives?|dramatically|"
                      r"eliminates?|across)\b", re.I)
    for name, sel in [("weakened_with_tell_words", True), ("weakened_without_tell_words", False)]:
        rs = [r for r in rows if r["label"] == "weakened" and bool(tell.search(r["claim"])) == sel]
        if rs:
            Ps, _ = arrays(rs)
            rep[f"subset:{name}"] = {"n": len(rs), "weakened_recall": float(np.mean(Ps.argmax(1) == 1)),
                                     "mean_p_weakened": float(Ps[:, 1].mean())}
    rep["by_transform"] = breakdown(rows, lambda r: f"{r['label']}/{r['transform']}")
    rep["by_domain"] = breakdown(rows, "domain")
    if all("p_conflicts" in r["pred_row"] for r in rows):
        hp = np.array([LABELS.index(h) for h in hierarchical_rule(rows)])
        rep["secondary_hierarchical_rule_acc"] = float((hp == y).mean())
    # exploratory: is miscalibration fixable by one temperature? fit on distill_dev, test on heldout_test
    dev = [r for r in rows if r["split"] == "distill_dev"]
    test = [r for r in rows if r["split"] == "heldout_test"]
    if dev and test:
        T = fit_temperature(*arrays(dev))
        Pt, yt = arrays(test)
        rep["exploratory_temperature"] = {"T_fit_on_dev": round(T, 3), "test_before": core(Pt, yt),
                                          "test_after": core(scaled(Pt, T), yt)}
    rep["real_cases"] = [{"id": r["id"], "real_id": r.get("real_id"), "label": r["label"],
                          "pred": LABELS[int(r["P"].argmax())], "conf": round(float(r["P"].max()), 3),
                          "p_true": round(float(r["P"][LABELS.index(r["label"])]), 3),
                          "label_confidence": r["label_confidence"], "claim": r["claim"]}
                         for r in sorted(rows, key=lambda r: r.get("real_id") or "") if r["subset"] == "real"]
    text = json.dumps(rep, indent=1, default=float)
    if args.json:
        Path(args.json).write_text(text)
    o = rep["overall"]
    print(f"n={o['n']} acc={o['accuracy']:.3f} macroF1={o['macro_f1']:.3f} ECE={o['ece']:.3f} "
          f"Brier={o['brier']:.3f} NLL={o['nll']:.3f} conf={o['mean_confidence']:.3f}")
    print("CI95", rep["overall_ci95"])
    print("per-class", {k: (v["precision"], v["recall"], v["f1"]) for k, v in rep["per_class"].items()})


if __name__ == "__main__":
    main()
