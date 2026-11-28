"""Is a DEAD-SIMPLE model already at the 0.72 floor? (most teams cleared it on their first submission.)

Our engineered pipeline sits at 0.718, just below a floor basic models clear on
submission one. Hypothesis: the signal is almost entirely in the POLICY table and
our driver/vehicle joins add noise. Test simplest-first baselines (frozen folds,
CatBoost, pooled OOF + fold mean+/-SD):
  A policy-only (native categoricals, decomposed date)
  B policy + MEAN-only driver/vehicle aggregates
  C all 107 engineered (ref 0.6991)
  D stable-32 (ref 0.7017)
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
EXCL = {"POLICY_ID", "CONVERT_IND", "CALL_NOTE", "SPLIT_FLAG", "QUOTE_DT",
        "CREDIT_SCORE_SCALED", "MONTHLY_PREMIUM"}


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _policy_feats(pol):
    base = pol.copy()
    dt = pd.to_datetime(base["QUOTE_DT"], errors="coerce")
    base["QUOTE_YEAR"] = dt.dt.year; base["QUOTE_MONTH"] = dt.dt.month; base["QUOTE_DOW"] = dt.dt.dayofweek
    return base.drop(columns=[c for c in EXCL if c in base]).reset_index(drop=True)


def _mean_aggs(pol, drv, veh):
    base = _policy_feats(pol)
    dn = ["DRIVER_AGE", "SAFETY_RATING", "HIGH_EDU_IND", "COMMUTE_MILES_DAILY",
          "TELEMATICS_OPT_IN", "ACCIDENT_FREE_YRS", "SAFETY_SCORE_ADJ"]
    vn = ["VEHICLE_AGE", "ANNUAL_MILEAGE", "ANTI_THEFT_IND", "SAFETY_FEATURE_SCORE", "GARAGE_IND"]
    dm = drv.groupby("POLICY_ID")[dn].mean().add_prefix("DRV_").reindex(pol["POLICY_ID"]).reset_index(drop=True)
    vm = veh.groupby("POLICY_ID")[vn].mean().add_prefix("VEH_").reindex(pol["POLICY_ID"]).reset_index(drop=True)
    return pd.concat([base, dm, vm], axis=1)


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
    print(f"{label:<34}{len(X.columns):>4} feats  OOF {roc_auc_score(y, oof):.4f}  fold {np.mean(fa):.4f} +/- {np.std(fa):.4f}", flush=True)


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    trd, trv = _read("train_drivers"), _read("train_vehicles")
    vad, vav = _read("valid_drivers"), _read("valid_vehicles")

    # A policy-only
    A = pd.concat([_policy_feats(tr_pol), _policy_feats(va_pol)], ignore_index=True)
    _oof(A, y, "A policy-only")
    # B policy + mean aggregates
    B = pd.concat([_mean_aggs(tr_pol, trd, trv), _mean_aggs(va_pol, vad, vav)], ignore_index=True)
    _oof(B, y, "B policy + mean-aggregates")
    # C all 107
    C = pd.concat([xgb._build_features(tr_pol, trd, trv), xgb._build_features(va_pol, vad, vav)], ignore_index=True)
    _oof(C, y, "C all-107 engineered")
    # D stable-32
    _oof(C[STABLE], y, "D stable-32")
    print("\n(floor to clear ~0.704 CV -> ~0.72 holdout)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
