"""POST-HOC (not pre-registered) diagnostics for CLEF_BASELINE.md: is Clef's grounded bias fixable
by temperature + per-class offsets fit on distill_dev, evaluated on heldout_test? And do the auxiliary
noul answers carry the weakened/grounded distinction?"""
import json
import numpy as np
from scipy.optimize import minimize
import evaluate as E

rows, _ = E.load("results/clef_groundbench.jsonl")
dev = [r for r in rows if r["split"] == "distill_dev"]
test = [r for r in rows if r["split"] == "heldout_test"]
Pd, yd = E.arrays(dev)
Pt, yt = E.arrays(test)


def app(P, th):
    Z = np.log(np.clip(P, 1e-12, 1)) / np.exp(th[0]) + np.r_[0, th[1:]]
    Z = np.exp(Z - Z.max(1, keepdims=True))
    return Z / Z.sum(1, keepdims=True)


th = minimize(lambda t: E.nll(app(Pd, t), yd), np.zeros(4), method="Nelder-Mead",
              options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-6}).x
out = {"T": float(np.exp(th[0])), "bias_vs_grounded": dict(zip(E.LABELS[1:], np.round(th[1:], 3).tolist()))}
for name, P in [("test_raw", Pt), ("test_recalibrated", app(Pt, th))]:
    c, f = E.core(P, yt), E.prf(P, yt)
    out[name] = {**{k: round(v, 4) for k, v in c.items()}, "per_class": f, "confusion": E.confusion(P, yt)}
y = np.array([E.LABELS.index(r["label"]) for r in rows])
m = np.isin(y, [0, 1])
out["aux_mean_by_label"] = {k: {l: round(float(np.mean([r["pred_row"][k] for r in rows if r["label"] == l])), 3)
                                for l in E.LABELS} for k in ["p_supported_as_stated", "p_conflicts", "p_same_subject"]}
s = np.array([r["pred_row"]["p_supported_as_stated"] for r in rows])
out["auroc_weak_vs_ground_from_1-p_supported_as_stated"] = E.auroc(1 - s[m], y[m] == 1)
out["auroc_weak_vs_ground_from_p_weakened"] = E.auroc(np.stack([r["P"] for r in rows])[m][:, 1], y[m] == 1)
json.dump(out, open("results/clef_posthoc.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("test_raw", "test_recalibrated")}, indent=1))
for k in ("test_raw", "test_recalibrated"):
    o = out[k]
    print(k, {a: o[a] for a in ("accuracy", "macro_f1", "ece", "brier")},
          {c: (o["per_class"][c]["precision"], o["per_class"][c]["recall"]) for c in E.LABELS})
print("confusion recalibrated", out["test_recalibrated"]["confusion"])


# --- robustness of the post-hoc recalibration ---------------------------------------------------
def fit(P, y):
    return minimize(lambda t: E.nll(app(P, t), y), np.zeros(4), method="Nelder-Mead",
                    options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-6}).x


rob = {}
th_rev = fit(Pt, yt)  # reverse direction: fit on test, evaluate on dev
rob["reverse_fit_test_eval_dev"] = {"T": float(np.exp(th_rev[0])), "bias": np.round(th_rev[1:], 2).tolist(),
                                    "dev_raw": E.core(Pd, yd), "dev_recal": E.core(app(Pd, th_rev), yd)}
# cluster bootstrap CI on test after recalibration (offsets held fixed at the dev fit)
Pr = app(Pt, th)
rng = np.random.default_rng(E.SEED)
groups = {}
for i, r in enumerate(test):
    groups.setdefault(r["excerpt_source_id"], []).append(i)
keys = sorted(groups)
st = []
for _ in range(E.N_BOOT):
    idx = np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
    st.append(E.core(Pr[idx], yt[idx]))
rob["test_recal_ci95"] = {k: [round(float(np.percentile([s[k] for s in st], q)), 4) for q in (2.5, 97.5)]
                          for k in ("accuracy", "macro_f1", "ece", "brier")}
# real cases (all splits) under the dev-fit recalibration
real = [r for r in rows if r["subset"] == "real"]
Pre, yre = E.arrays(real)
rob["real_raw"], rob["real_recal"] = E.core(Pre, yre), E.core(app(Pre, th), yre)
rob["real_recal_preds"] = [(r["real_id"], r["label"], E.LABELS[int(p.argmax())], round(float(p.max()), 2))
                           for r, p in zip(real, app(Pre, th))]
# prior sensitivity: realistic audit stream where ~80% of citations are grounded.
# Reweight test cases so the class mix is 80/10/5/5 and report precision of "problem" flags.
w_target = np.array([0.80, 0.10, 0.05, 0.05])
cnt = np.bincount(yt, minlength=4) / len(yt)
w = (w_target / cnt)[yt]
pred = Pr.argmax(1)
flag = pred != 0
rob["prior_80pct_grounded"] = {
    "weighted_accuracy": float(np.sum(w * (pred == yt)) / w.sum()),
    "flag_precision": float(np.sum(w * (flag & (yt != 0))) / np.sum(w * flag)),
    "flag_recall": float(np.sum(w * (flag & (yt != 0))) / np.sum(w * (yt != 0))),
    "false_flag_rate_on_grounded": float(np.mean(flag[yt == 0]))}
json.dump(rob, open("results/clef_posthoc_robustness.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in rob.items() if k != "real_recal_preds"}, indent=1, default=float))
for t in rob["real_recal_preds"]:
    if t[1] != "grounded" or t[2] != "grounded":
        print(t)
