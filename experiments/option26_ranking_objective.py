"""Test the one untested idea: a ranking objective (rank:pairwise) vs logloss.

AUC only cares about rank order, so a pairwise-ranking loss MIGHT beat binary
logloss. Compare, via frozen 5-fold CV OOF AUC on the stable-32 features:
  - XGBoost binary:logistic  (our current objective)
  - XGBoost rank:pairwise    (optimizes pairwise ordering directly)
Also CatBoost Logloss vs a rank-style check is skipped (pairwise needs query
groups that don't fit a flat binary task cleanly).

Baseline XGB on stable-32 CV OOF = 0.6956.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgbm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.option2_encoding_xgboost import TUNED, _build_pipeline
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH_CARD_THRESHOLD = 20
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    X = pd.concat([xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles")),
                   xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))],
                  ignore_index=True)[STABLE]
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    high = [c for c in cat if X[c].nunique() > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if c not in high]

    params = dict(max_depth=TUNED["max_depth"], learning_rate=TUNED["learning_rate"],
                  subsample=TUNED["subsample"], colsample_bytree=TUNED["colsample_bytree"],
                  reg_lambda=TUNED["reg_lambda"], gamma=TUNED["gamma"],
                  min_child_weight=TUNED["min_child_weight"], tree_method="hist",
                  random_state=SEED, n_jobs=-1)
    n_est = TUNED["n_estimators"]

    oof_log = np.zeros(len(y)); oof_rank = np.zeros(len(y))
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        # shared preprocessing (freq-enc ZIP + one-hot low-card)
        pre = _build_pipeline(X.iloc[ti], high, low, num, "frequency", TUNED).named_steps["pre"]
        Xtr = pre.fit_transform(X.iloc[ti]); Xva = pre.transform(X.iloc[vi])
        ytr = y.iloc[ti].to_numpy()
        # logistic
        clf = xgbm.XGBClassifier(objective="binary:logistic", n_estimators=n_est, eval_metric="auc", **params)
        clf.fit(Xtr, ytr); oof_log[vi] = clf.predict_proba(Xva)[:, 1]
        # rank:pairwise (single group = whole fold)
        rk = xgbm.XGBRanker(objective="rank:pairwise", n_estimators=n_est, eval_metric="auc", **params)
        rk.fit(Xtr, ytr, group=[Xtr.shape[0]])
        oof_rank[vi] = rk.predict(Xva)

    a_log = roc_auc_score(y, oof_log); a_rank = roc_auc_score(y, oof_rank)
    print(f"XGBoost binary:logistic  OOF AUC: {a_log:.4f}", flush=True)
    print(f"XGBoost rank:pairwise    OOF AUC: {a_rank:.4f}", flush=True)
    print(f"delta (rank - logistic): {a_rank - a_log:+.4f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
