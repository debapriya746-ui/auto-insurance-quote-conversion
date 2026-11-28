"""Test price binning (continuous -> low/mid/high categorical).

Trees bin internally, so manual bins usually don't help - but as a CATEGORICAL,
CatBoost may use price-bins in feature combinations. Test on the simple_plus 38
set: keep raw price + add tercile/quintile price category; and a variant that
REPLACES raw price with the bin. CatBoost 5-fold OOF vs baseline ~0.7024.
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
DROP = ["DRIVER_DRIVER_AGE_MONTHS_mean", "DRIVER_DRIVER_AGE_MONTHS_std", "VEHICLE_DEPRECIATION_FACTOR_max"]
FEATS = [c for c in STABLE if c not in DROP]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _build(pol, d, v):
    base = xgb._build_features(pol, d, v).reset_index(drop=True)[FEATS]
    return pd.concat([base, _primary_driver(d, pol["POLICY_ID"])], axis=1)


def _oof(X, y, label):
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    sub = X.copy()
    for c in cat:
        sub[c] = sub[c].astype("object").where(sub[c].notna(), "__MISSING__").astype(str)
    oof = np.zeros(len(y)); fa = []
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(sub, y):
        m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                               eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(sub.iloc[ti], y.iloc[ti], cat_features=cat))
        p = m.predict_proba(Pool(sub.iloc[vi], cat_features=cat))[:, 1]
        oof[vi] = p; fa.append(roc_auc_score(y.iloc[vi], p))
    print(f"{label:<34}{len(X.columns):>4}f  OOF {roc_auc_score(y, oof):.4f}  fold {np.mean(fa):.4f} +/- {np.std(fa):.4f}", flush=True)


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    X = pd.concat([_build(tr_pol, _read("train_drivers"), _read("train_vehicles")),
                   _build(va_pol, _read("valid_drivers"), _read("valid_vehicles"))], ignore_index=True)

    q = X["QUOTED_AMT"]
    bin3 = pd.qcut(q, 3, labels=["low", "mid", "high"], duplicates="drop").astype("object").astype(str)
    bin5 = pd.qcut(q, 5, labels=["q1", "q2", "q3", "q4", "q5"], duplicates="drop").astype("object").astype(str)

    _oof(X, y, "baseline (raw price, 38f)")
    Xb3 = X.copy(); Xb3["PRICE_BIN3"] = bin3.to_numpy()
    _oof(Xb3, y, "+ price tercile (keep raw)")
    Xb5 = X.copy(); Xb5["PRICE_BIN5"] = bin5.to_numpy()
    _oof(Xb5, y, "+ price quintile (keep raw)")
    Xr = X.drop(columns="QUOTED_AMT").copy(); Xr["PRICE_BIN5"] = bin5.to_numpy()
    _oof(Xr, y, "replace raw price with quintile")
    print("\n(baseline to beat ~0.7024)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
