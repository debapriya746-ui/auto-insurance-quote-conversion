"""Confirm: does the re-tuned config beat CATBOOST_TUNED on the 43-feature best set?"""
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.option30_retest_primary_state import _primary_driver
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]
RETUNED = json.load(open(qc.ROOT / "configs" / "catboost_simple_retuned.json"))


def rd(k):
    return pd.read_csv(qc.FILES[k], dtype={"POLICY_ID": "string"})


def z3(p):
    z = pd.to_numeric(p["ZIP_CD"], errors="coerce")
    return (z // 100).astype("Int64").astype("string").fillna("__MISSING__").astype(str).to_numpy()


def build(p, d, v, edges):
    b = xgb._build_features(p, d, v).reset_index(drop=True)[STABLE]
    e = pd.DataFrame(index=range(len(p)))
    e["ZIP3"] = z3(p)
    q = pd.to_numeric(p["QUOTED_AMT"], errors="coerce")
    e["PRICE_BIN5"] = pd.cut(q, bins=edges, labels=["q1", "q2", "q3", "q4", "q5"], include_lowest=True).astype("object").astype(str).to_numpy()
    return pd.concat([b, _primary_driver(d, p["POLICY_ID"]), e], axis=1)


def main():
    tp, vp = rd("train_policy"), rd("valid_features")
    ytr = tp.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    yva = vt.reindex(vp["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([ytr, yva], ignore_index=True)
    aq = pd.concat([pd.to_numeric(tp["QUOTED_AMT"], errors="coerce"), pd.to_numeric(vp["QUOTED_AMT"], errors="coerce")], ignore_index=True)
    edges = list(aq.quantile([0, .2, .4, .6, .8, 1.0]).to_numpy()); edges[0], edges[-1] = -np.inf, np.inf
    X = pd.concat([build(tp, rd("train_drivers"), rd("train_vehicles"), edges),
                   build(vp, rd("valid_drivers"), rd("valid_vehicles"), edges)], ignore_index=True)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for c in cat:
        X[c] = X[c].astype("object").where(X[c].notna(), "__MISSING__").astype(str)

    def oof(params, label):
        o = np.zeros(len(y)); fa = []
        for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
            m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss", eval_metric="AUC",
                                   random_seed=SEED, verbose=False, thread_count=-1, **params)
            m.fit(Pool(X.iloc[ti], y.iloc[ti], cat_features=cat))
            o[vi] = m.predict_proba(Pool(X.iloc[vi], cat_features=cat))[:, 1]; fa.append(roc_auc_score(y.iloc[vi], o[vi]))
        print(f"{label:<18} OOF {roc_auc_score(y, o):.4f}  fold {np.mean(fa):.4f} +/- {np.std(fa):.4f}", flush=True)

    oof(CATBOOST_TUNED, "CATBOOST_TUNED")
    oof(RETUNED, "re-tuned")


if __name__ == "__main__":
    main()
