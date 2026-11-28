"""Feature-subspace bagged CatBoost ensemble - manufacture diversity internally.

Each member trains on a RANDOM 65% subset of features + its own seed, so members
decorrelate (random subspace method). Rank-average them. If the bag beats the
single model (CV 0.7052), diversity helped and we generate a submission.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.option30_retest_primary_state import _primary_driver
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
N_MEMBERS = 12
FRAC = 0.65
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]
OUT = qc.ROOT / "submissions" / "submission_subspace_bag.csv"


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
    out = pd.concat([b, _primary_driver(d, p["POLICY_ID"]), e], axis=1)
    for c in out.select_dtypes(include=["object", "string", "category"]).columns:
        out[c] = out[c].astype("object").where(out[c].notna(), "__MISSING__").astype(str)
    return out


def _member_oof(X, y, feats, seed):
    cat = [c for c in feats if c in X.select_dtypes(include=["object", "string", "category"]).columns]
    sub = X[feats]
    oof = np.zeros(len(y))
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(sub, y):
        m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss", eval_metric="AUC",
                               random_seed=seed, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(sub.iloc[ti], y.iloc[ti], cat_features=cat))
        oof[vi] = m.predict_proba(Pool(sub.iloc[vi], cat_features=cat))[:, 1]
    return oof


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
    allf = X.columns.tolist()

    # full single model OOF (reference)
    full = _member_oof(X, y, allf, SEED)
    print(f"single model OOF: {roc_auc_score(y, full):.4f}", flush=True)

    rng = np.random.default_rng(SEED)
    oofs = []
    for i in range(N_MEMBERS):
        feats = list(rng.choice(allf, size=int(len(allf) * FRAC), replace=False))
        o = _member_oof(X, y, feats, SEED + i)
        oofs.append(rankdata(o) / len(o))
        bag = np.mean(oofs, axis=0)
        print(f"member {i+1:2d} ({len(feats)}f) alone {roc_auc_score(y, o):.4f} | bag-so-far {roc_auc_score(y, bag):.4f}", flush=True)

    bag = np.mean(oofs, axis=0)
    mixed = roc_auc_score(y, 0.5 * (rankdata(full) / len(full)) + 0.5 * bag)
    print(f"\nsubspace bag OOF: {roc_auc_score(y, bag):.4f} | bag+full OOF: {mixed:.4f} | single: {roc_auc_score(y, full):.4f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
