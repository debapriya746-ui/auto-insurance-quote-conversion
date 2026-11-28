"""Caruana greedy hill-climbing ensemble over OOF predictions (low-signal-robust).

Build 5-fold OOF for a diverse model library on the 43-feature best set, then
greedily add the model (with replacement) that most improves OOF AUC. Weights =
selection counts. Compared to the best single model and a simple average.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.option10_glm import _glm
from experiments.option30_retest_primary_state import _primary_driver
from models.generate_diverse_ensemble import _models
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH = 20
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _z3(p):
    z = pd.to_numeric(p["ZIP_CD"], errors="coerce")
    return (z // 100).astype("Int64").astype("string").fillna("__MISSING__").astype(str).to_numpy()


def _build(p, d, v, edges):
    b = xgb._build_features(p, d, v).reset_index(drop=True)[STABLE]
    e = pd.DataFrame(index=range(len(p)))
    e["ZIP3"] = _z3(p)
    q = pd.to_numeric(p["QUOTED_AMT"], errors="coerce")
    e["PRICE_BIN5"] = pd.cut(q, bins=edges, labels=["q1", "q2", "q3", "q4", "q5"], include_lowest=True).astype("object").astype(str).to_numpy()
    return pd.concat([b, _primary_driver(d, p["POLICY_ID"]), e], axis=1)


def _hillclimb(P, y, n_iter=60, use_rank=True):
    names = list(P)
    base = {k: (rankdata(P[k]) / len(P[k]) if use_rank else P[k]) for k in names}
    best0 = max(names, key=lambda k: roc_auc_score(y, base[k]))
    ens = [best0]
    for _ in range(n_iter - 1):
        bk, bs = None, -1
        for k in names:
            cand = np.mean([base[m] for m in ens + [k]], axis=0)
            s = roc_auc_score(y, cand)
            if s > bs:
                bk, bs = k, s
        ens.append(bk)
    cnt = Counter(ens)
    weights = {k: round(cnt[k] / len(ens), 3) for k in names if cnt[k]}
    return weights, roc_auc_score(y, np.mean([base[m] for m in ens], axis=0))


def main():
    tp, vp = _read("train_policy"), _read("valid_features")
    ytr = tp.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    yva = vt.reindex(vp["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([ytr, yva], ignore_index=True)
    aq = pd.concat([pd.to_numeric(tp["QUOTED_AMT"], errors="coerce"), pd.to_numeric(vp["QUOTED_AMT"], errors="coerce")], ignore_index=True)
    edges = list(aq.quantile([0, .2, .4, .6, .8, 1.0]).to_numpy()); edges[0], edges[-1] = -np.inf, np.inf

    X = pd.concat([_build(tp, _read("train_drivers"), _read("train_vehicles"), edges),
                   _build(vp, _read("valid_drivers"), _read("valid_vehicles"), edges)], ignore_index=True)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    high = [c for c in cat if X[c].nunique() > HIGH]

    keys = ["xgb", "cat", "cat2", "lgb", "et", "hg", "glm"]
    oof = {k: np.zeros(len(y)) for k in keys}
    for k, (ti, vi) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y), 1):
        preds = _models(X.iloc[ti], y.iloc[ti], X.iloc[vi], cat, high, num)
        for m in ["xgb", "cat", "cat2", "lgb", "et", "hg"]:
            oof[m][vi] = preds[m]
        g = _glm(X.iloc[ti]); g.fit(X.iloc[ti], y.iloc[ti]); oof["glm"][vi] = g.predict_proba(X.iloc[vi])[:, 1]
        print(f"fold {k}/5 done", flush=True)

    print("\nLibrary OOF AUC:", flush=True)
    for m in keys:
        print(f"  {m:5} {roc_auc_score(y, oof[m]):.4f}", flush=True)
    simple = roc_auc_score(y, np.mean([rankdata(oof[m]) for m in keys], axis=0))
    print(f"\nSimple rank-average (all): {simple:.4f}", flush=True)
    w_rank, a_rank = _hillclimb(oof, y, use_rank=True)
    w_prob, a_prob = _hillclimb(oof, y, use_rank=False)
    print(f"Hill-climb (rank):  AUC {a_rank:.4f}  weights {w_rank}", flush=True)
    print(f"Hill-climb (prob):  AUC {a_prob:.4f}  weights {w_prob}", flush=True)
    print(f"\nBest single model: {max(keys, key=lambda k: roc_auc_score(y, oof[k]))} "
          f"{max(roc_auc_score(y, oof[k]) for k in keys):.4f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
