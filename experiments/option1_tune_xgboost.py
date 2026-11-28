"""Option 1: CV-based hyperparameter tuning of the XGBoost primary-vehicle model.

Tuning is done with StratifiedKFold CV on TRAINING data only (roc_auc). The
validation set is never seen during tuning and is used only as the final judge,
so its AUC is directly comparable to the untuned baseline (0.6767).
"""

from __future__ import annotations

import pandas as pd
from scipy.stats import randint, uniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026


def _load(split):
    key = {"train": ("train_policy", "train_drivers", "train_vehicles"),
           "valid": ("valid_features", "valid_drivers", "valid_vehicles")}[split]
    pol = pd.read_csv(qc.FILES[key[0]], dtype={"POLICY_ID": "string"})
    drv = pd.read_csv(qc.FILES[key[1]], dtype={"POLICY_ID": "string"})
    veh = pd.read_csv(qc.FILES[key[2]], dtype={"POLICY_ID": "string"})
    if split == "train":
        y = pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    else:
        tgt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
        y = tgt.reindex(pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    return pol, drv, veh, y


def main():
    tr_pol, tr_drv, tr_veh, y = _load("train")
    va_pol, va_drv, va_veh, vy = _load("valid")
    train = xgb._build_features(tr_pol, tr_drv, tr_veh)
    valid = xgb._build_features(va_pol, va_drv, va_veh)

    pipeline = xgb._make_model(train)
    pipeline.named_steps["xgboost"].set_params(n_jobs=1)  # let the search parallelize

    param_dist = {
        "xgboost__n_estimators": randint(300, 1100),
        "xgboost__max_depth": randint(3, 7),
        "xgboost__learning_rate": uniform(0.01, 0.06),
        "xgboost__min_child_weight": randint(3, 12),
        "xgboost__subsample": uniform(0.6, 0.35),
        "xgboost__colsample_bytree": uniform(0.6, 0.35),
        "xgboost__reg_lambda": uniform(0.0, 10.0),
        "xgboost__gamma": uniform(0.0, 2.0),
    }

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_dist,
        n_iter=40,
        scoring="roc_auc",
        cv=StratifiedKFold(4, shuffle=True, random_state=SEED),
        random_state=SEED,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(train, y)

    proba = search.best_estimator_.predict_proba(valid)[:, 1]
    tuned = qc._metrics(vy, proba)

    print("\n=== Best CV params ===")
    for k, v in sorted(search.best_params_.items()):
        print(f"  {k.replace('xgboost__',''):<18} {v}")
    print(f"\nBest CV roc_auc (train, 4-fold): {search.best_score_:.4f}")
    print(f"\n{'metric':<24}{'baseline':>10}{'tuned':>10}{'delta':>10}")
    print("-" * 54)
    baseline = {"auc_roc": 0.6767, "precision_at_top_decile": 0.2575,
                "top_decile_lift": 2.304, "brier_score": 0.0953}
    for k in ("auc_roc", "precision_at_top_decile", "top_decile_lift", "brier_score"):
        print(f"{k:<24}{baseline[k]:>10.4f}{tuned[k]:>10.4f}{tuned[k]-baseline[k]:>+10.4f}")


if __name__ == "__main__":
    main()
