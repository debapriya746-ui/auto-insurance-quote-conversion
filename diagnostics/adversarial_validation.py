"""Adversarial validation: are train+validation and holdout the same distribution?

Label every labeled row 0 and every holdout row 1, train CatBoost on the same
features to predict 'is holdout?', report 5-fold OOF AUC.
  AUC ~0.5  -> indistinguishable; random CV is valid; OOF<->leaderboard gap is benign.
  AUC >>0.5 -> real shift; the feature importances name what differs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def main():
    labeled = pd.concat([
        xgb._build_features(_read("train_policy"), _read("train_drivers"), _read("train_vehicles")),
        xgb._build_features(_read("valid_features"), _read("valid_drivers"), _read("valid_vehicles")),
    ], ignore_index=True)
    holdout = xgb._build_features(_read("holdout_features"), _read("holdout_drivers"), _read("holdout_vehicles"))

    X = pd.concat([labeled, holdout], ignore_index=True)
    is_holdout = np.r_[np.zeros(len(labeled), int), np.ones(len(holdout), int)]
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for c in cat:
        X[c] = X[c].astype("object").where(X[c].notna(), "__MISSING__").astype(str)
    print(f"labeled={len(labeled):,}  holdout={len(holdout):,}  features={X.shape[1]}", flush=True)

    oof = np.zeros(len(X))
    imp = np.zeros(X.shape[1])
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, is_holdout):
        m = CatBoostClassifier(iterations=400, learning_rate=0.05, depth=5, loss_function="Logloss",
                               eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1)
        m.fit(Pool(X.iloc[ti], is_holdout[ti], cat_features=cat))
        oof[vi] = m.predict_proba(Pool(X.iloc[vi], cat_features=cat))[:, 1]
        imp += m.get_feature_importance(Pool(X.iloc[ti], is_holdout[ti], cat_features=cat)) / 5

    auc = roc_auc_score(is_holdout, oof)
    print(f"\nAdversarial AUC (is-holdout classifier): {auc:.4f}", flush=True)
    if auc < 0.55:
        print("-> ~0.5: train+valid and holdout are INDISTINGUISHABLE. Random CV is valid; no shift.", flush=True)
    else:
        print("-> SHIFT detected. Top features separating holdout from labeled:", flush=True)
    rank = pd.DataFrame({"feature": X.columns, "importance": imp}).sort_values("importance", ascending=False)
    print(rank.head(12).to_string(index=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
