"""Bin OTHER continuous features to categorical (like price-quintile), on the best set.

Price-quintile helped by unlocking CatBoost's categorical combinations. Test the
same for driver age, annual mileage, and credit score: add a quintile/band
CATEGORICAL alongside the raw numeric. Base = the 43-feature best model (CV ~0.7052).
"""

from __future__ import annotations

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


def rd(k):
    return pd.read_csv(qc.FILES[k], dtype={"POLICY_ID": "string"})


def z3(p):
    z = pd.to_numeric(p["ZIP_CD"], errors="coerce")
    return (z // 100).astype("Int64").astype("string").fillna("__MISSING__").astype(str).to_numpy()


def _bestbuild(p, d, v, edges):
    b = xgb._build_features(p, d, v).reset_index(drop=True)[STABLE]
    e = pd.DataFrame(index=range(len(p)))
    e["ZIP3"] = z3(p)
    q = pd.to_numeric(p["QUOTED_AMT"], errors="coerce")
    e["PRICE_BIN5"] = pd.cut(q, bins=edges, labels=["q1", "q2", "q3", "q4", "q5"], include_lowest=True).astype("object").astype(str).to_numpy()
    return pd.concat([b, _primary_driver(d, p["POLICY_ID"]), e], axis=1)


def _qbin(series, edges, labels):
    return pd.cut(series, bins=edges, labels=labels, include_lowest=True).astype("object").astype(str).to_numpy()


def _oof(X, y, label):
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    sub = X.copy()
    for c in cat:
        sub[c] = sub[c].astype("object").where(sub[c].notna(), "__MISSING__").astype(str)
    o = np.zeros(len(y)); fa = []
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(sub, y):
        m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss", eval_metric="AUC",
                               random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(sub.iloc[ti], y.iloc[ti], cat_features=cat))
        o[vi] = m.predict_proba(Pool(sub.iloc[vi], cat_features=cat))[:, 1]; fa.append(roc_auc_score(y.iloc[vi], o[vi]))
    print(f"{label:<34}{len(X.columns):>4}f  OOF {roc_auc_score(y, o):.4f}  fold {np.mean(fa):.4f} +/- {np.std(fa):.4f}", flush=True)


def main():
    tp, vp = rd("train_policy"), rd("valid_features")
    ytr = tp.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    yva = vt.reindex(vp["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([ytr, yva], ignore_index=True)
    aq = pd.concat([pd.to_numeric(tp["QUOTED_AMT"], errors="coerce"), pd.to_numeric(vp["QUOTED_AMT"], errors="coerce")], ignore_index=True)
    pedges = list(aq.quantile([0, .2, .4, .6, .8, 1.0]).to_numpy()); pedges[0], pedges[-1] = -np.inf, np.inf

    base = pd.concat([_bestbuild(tp, rd("train_drivers"), rd("train_vehicles"), pedges),
                      _bestbuild(vp, rd("valid_drivers"), rd("valid_vehicles"), pedges)], ignore_index=True)

    # domain / quintile edges from the base columns
    age_e = [-np.inf, 25, 35, 50, 65, np.inf]; age_l = ["<25", "25-35", "35-50", "50-65", "65+"]
    cr_e = [-np.inf, 580, 670, 740, np.inf]; cr_l = ["poor", "fair", "good", "excellent"]
    mi = base["VEHICLE_ANNUAL_MILEAGE_mean"]
    mi_e = list(mi.quantile([0, .2, .4, .6, .8, 1.0]).to_numpy()); mi_e[0], mi_e[-1] = -np.inf, np.inf
    mi_l = ["m1", "m2", "m3", "m4", "m5"]

    _oof(base, y, "best base (43f)")
    b1 = base.copy(); b1["AGE_BAND"] = _qbin(base["DRIVER_DRIVER_AGE_mean"], age_e, age_l)
    _oof(b1, y, "+ driver age band")
    b2 = base.copy(); b2["CREDIT_BAND"] = _qbin(base["CREDIT_SCORE"], cr_e, cr_l)
    _oof(b2, y, "+ credit tier")
    b3 = base.copy(); b3["MILEAGE_BAND"] = _qbin(mi, mi_e, mi_l)
    _oof(b3, y, "+ mileage quintile")
    b4 = base.copy()
    b4["AGE_BAND"] = _qbin(base["DRIVER_DRIVER_AGE_mean"], age_e, age_l)
    b4["CREDIT_BAND"] = _qbin(base["CREDIT_SCORE"], cr_e, cr_l)
    b4["MILEAGE_BAND"] = _qbin(mi, mi_e, mi_l)
    _oof(b4, y, "+ all three bands")
    print("\n(base to beat ~0.7052)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
