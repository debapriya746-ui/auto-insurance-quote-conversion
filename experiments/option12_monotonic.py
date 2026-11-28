"""Option 12: monotonic constraints (literature-backed regularization).

Domain knowledge: conversion should DECREASE as price (QUOTED_AMT) rises and
INCREASE with CREDIT_SCORE (both confirmed by univariate direction). Enforcing
these as monotone constraints regularizes the model toward sensible behavior,
which can improve generalization on a low-signal problem (and may help the
holdout more than validation). Tested on the tuned CatBoost (baseline 0.6909).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep(frame, cat):
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o


def _auc(train, valid, y, vy, cat, monotone):
    i_tr, i_es = train_test_split(np.arange(len(y)), test_size=0.15, random_state=SEED, stratify=y)
    params = dict(CATBOOST_TUNED)
    if monotone:
        params["monotone_constraints"] = monotone
    m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss",
                           eval_metric="AUC", random_seed=SEED, verbose=False,
                           thread_count=-1, od_type="Iter", od_wait=150, **params)
    m.fit(Pool(train.iloc[i_tr], y.iloc[i_tr], cat_features=cat),
          eval_set=Pool(train.iloc[i_es], y.iloc[i_es], cat_features=cat), use_best_model=True)
    return qc._metrics(vy, m.predict_proba(Pool(valid, cat_features=cat))[:, 1])["auc_roc"]


def main():
    tr_pol = _read("train_policy")
    y = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    vy = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)

    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    cat = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    tr, va = _prep(train, cat), _prep(valid, cat)

    variants = {
        "no constraints (baseline)": None,
        "price down": {"QUOTED_AMT": -1},
        "price down + credit up": {"QUOTED_AMT": -1, "CREDIT_SCORE": 1},
    }
    print(f"{'variant':<30}{'AUC':>9}")
    print("-" * 39)
    for name, mono in variants.items():
        auc = _auc(tr, va, y, vy, cat, mono)
        print(f"{name:<30}{auc:>9.4f}")


if __name__ == "__main__":
    main()
