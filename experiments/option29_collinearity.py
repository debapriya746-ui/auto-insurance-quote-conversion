"""Does multicollinearity remain in stable-32, and does removing it change AUC?

Permutation importance selects by predictive value, not independence, so collinear
features can survive. List the collinear pairs inside stable-32, then CV-test the
full set vs a de-collinearized set (drop the redundant twin of each >0.97 pair).
Tree models are robust to collinearity, so we expect ~no AUC change.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]
# redundant twins to drop (keep the more interpretable member of each collinear pair)
DROP = ["DRIVER_DRIVER_AGE_MONTHS_mean", "DRIVER_DRIVER_AGE_MONTHS_std",
        "VEHICLE_DEPRECIATION_FACTOR_max"]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _oof(X, y, cols):
    cat = [c for c in X[cols].columns if c in X.select_dtypes(include=["object", "string", "category"]).columns]
    sub = X[cols].copy()
    for c in cat:
        sub[c] = sub[c].astype("object").where(sub[c].notna(), "__MISSING__").astype(str)
    oof = np.zeros(len(y)); fa = []
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(sub, y):
        m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                               eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(sub.iloc[ti], y.iloc[ti], cat_features=cat))
        p = m.predict_proba(Pool(sub.iloc[vi], cat_features=cat))[:, 1]
        oof[vi] = p; fa.append(roc_auc_score(y.iloc[vi], p))
    return roc_auc_score(y, oof), np.mean(fa), np.std(fa)


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    X = pd.concat([xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles")),
                   xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))],
                  ignore_index=True)[STABLE]

    num = X[STABLE].select_dtypes(include="number")
    corr = num.corr().abs()
    print("=== Collinear pairs inside stable-32 (|corr| > 0.90) ===")
    for a in corr.columns:
        for b in corr.columns:
            if a < b and corr.loc[a, b] > 0.90:
                print(f"  {a:34} ~ {b:34} {corr.loc[a,b]:.3f}")

    full = _oof(X, y, STABLE)
    pruned_cols = [c for c in STABLE if c not in DROP]
    pruned = _oof(X, y, pruned_cols)
    print(f"\n{'set':<28}{'n':>4}{'OOF AUC':>10}{'fold mean+/-SD':>20}")
    print("-" * 62)
    print(f"{'stable-32 (full)':<28}{len(STABLE):>4}{full[0]:>10.4f}   {full[1]:.4f} +/- {full[2]:.4f}")
    print(f"{'de-collinearized':<28}{len(pruned_cols):>4}{pruned[0]:>10.4f}   {pruned[1]:.4f} +/- {pruned[2]:.4f}")
    print(f"\nAUC delta: {pruned[0]-full[0]:+.4f}  (dropped {DROP})")
    print("DONE")


if __name__ == "__main__":
    main()
