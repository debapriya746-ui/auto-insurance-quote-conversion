"""Nested blend-weight selection vs equal weights (pre-registered).

For each of the 15 frozen folds: grid-search simplex weights (step 0.05, 231 combos)
for the rank blend of the members, maximizing AUC on the OTHER 4 folds' OOF rows of
that repeat only; apply the chosen weights to the held-out fold. Compare with equal
weights on the same fold. PASS rule: tuned - equal > 1 SD of the 15 paired diffs.
Info only: fixed 80/10/10 (CB-heavy, the old tree_ensemble style) and teammate 53/14/33.
Caveat: OOF predictions on inner rows come from base models whose training data
included the outer fold (standard CV-of-stacking; small bias, no label of the outer
fold is used to pick weights).

Usage: python -m experiments.option44_nested_blend_weights [cb_oof ebm_oof xgb_oof]
       default members: baseline ebm xgb
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from experiments import newmodel_common as nc

STEP = 0.05


def simplex(k, step=STEP):
    n = round(1 / step)
    return np.array([np.array(c) * step for c in itertools.product(range(n + 1), repeat=k) if sum(c) == n])


def main(names):
    y = nc.load()["y"] if False else None  # avoid slow feature build: labels from saved splits below
    import pandas as pd

    from src import quote_conversion as qc
    tp = pd.read_csv(qc.FILES["train_policy"], dtype={"POLICY_ID": "string"})
    vp = pd.read_csv(qc.FILES["valid_features"], dtype={"POLICY_ID": "string"})
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y = np.r_[tp["CONVERT_IND"].astype(int).to_numpy(), vt.reindex(vp["POLICY_ID"]).astype(int).to_numpy()]

    oofs = [nc.load_oof(n) for n in names]
    R = [np.vstack([rankdata(o[r]) / len(y) for r in range(nc.N_REPEATS)]) for o in oofs]
    W = simplex(len(names))
    eq = np.full(len(names), 1 / len(names))
    fixed = {"CB-heavy 80/10/10": np.array([0.8, 0.1, 0.1]), "teammate 53/14/33": np.array([0.53, 0.14, 0.33])}
    print(f"members {names}; {len(W)} weight combos (step {STEP})", flush=True)

    rows = []
    for r, f, tr, va in nc.folds(y):
        S_in = np.stack([Rm[r, tr] for Rm in R], axis=1)
        S_out = np.stack([Rm[r, va] for Rm in R], axis=1)
        inner = np.array([roc_auc_score(y[tr], S_in @ w) for w in W])
        w_best = W[inner.argmax()]
        rec = {"r": r, "f": f, "w": w_best, "tuned": roc_auc_score(y[va], S_out @ w_best),
               "equal": roc_auc_score(y[va], S_out @ eq),
               "inner_gain": inner.max() - roc_auc_score(y[tr], S_in @ eq)}
        for k, w in fixed.items():
            rec[k] = roc_auc_score(y[va], S_out @ w)
        rows.append(rec)
        print(f"  r{r} f{f}: weights {np.round(w_best, 2).tolist()}  inner gain {rec['inner_gain']:+.4f}  "
              f"outer tuned {rec['tuned']:.4f} vs equal {rec['equal']:.4f}", flush=True)

    t, e = np.array([x["tuned"] for x in rows]), np.array([x["equal"] for x in rows])
    d = t - e
    print(f"\nequal weights      fold AUC {e.mean():.4f}")
    print(f"nested-tuned       fold AUC {t.mean():.4f}  diff {d.mean():+.4f} (SD {d.std(ddof=1):.4f}, "
          f"wins {(d > 0).sum()}/15)  -> {'PASS' if d.mean() > d.std(ddof=1) else 'fail'}")
    print(f"  mean inner (optimistic) gain: {np.mean([x['inner_gain'] for x in rows]):+.4f}")
    Wall = np.array([x["w"] for x in rows])
    print(f"  chosen weights mean {np.round(Wall.mean(0), 2).tolist()}  min {Wall.min(0).tolist()}  max {Wall.max(0).tolist()}")
    for k in fixed:
        v = np.array([x[k] for x in rows]) - e
        print(f"(info) {k:18s} vs equal: {v.mean():+.4f} (SD {v.std(ddof=1):.4f}, wins {(v > 0).sum()}/15)")
    print("DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["baseline", "ebm", "xgb"])
