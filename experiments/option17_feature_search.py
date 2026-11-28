"""Reconsider dropped/under-used features with RELIABLE CV (not the bad split).

We dropped MAKE_MODEL and judged ZIP/CAT_ZONE on the single validation split that
later proved misleading. CatBoost's ordered target encoding is leak-free and may
extract signal the naive per-level encoding couldn't. Test, via 5-fold CV OOF on
all labeled data (CatBoost, tuned), these additions to the current feature set:
  - DAYS_SINCE_START  : continuous time trend (conversion declines 2015->2018)
  - MAKE_MODEL         : primary-vehicle + mode full make:model, as CatBoost cats
  - CAT_ZONE_CAT       : CAT_ZONE as categorical instead of numeric

Baseline CatBoost CV OOF = 0.6991.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
EPOCH = pd.Timestamp("2015-01-01")


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _mode(s):
    m = s.dropna().mode()
    return m.iloc[0] if len(m) else np.nan


def _additions(policy, vehicles, which):
    out = pd.DataFrame(index=range(len(policy)))
    if "time" in which:
        dt = pd.to_datetime(policy["QUOTE_DT"], errors="coerce")
        out["DAYS_SINCE_START"] = (dt - EPOCH).dt.days.to_numpy()
    if "makemodel" in which:
        prim = vehicles[vehicles["CAR_NO"].eq(1)].set_index("POLICY_ID")["MAKE_MODEL"]
        mode = vehicles.groupby("POLICY_ID")["MAKE_MODEL"].agg(_mode)
        out["PRIMARY_MAKE_MODEL"] = policy["POLICY_ID"].map(prim).astype("string").fillna("__MISSING__").to_numpy()
        out["MAKE_MODEL_MODE"] = policy["POLICY_ID"].map(mode).astype("string").fillna("__MISSING__").to_numpy()
    return out


def _build(policy, drivers, vehicles, which):
    base = xgb._build_features(policy, drivers, vehicles).reset_index(drop=True)
    add = _additions(policy, vehicles, which)
    out = pd.concat([base, add], axis=1)
    if "catzone_cat" in which and "CAT_ZONE" in out.columns:
        out["CAT_ZONE"] = out["CAT_ZONE"].astype("string").fillna("__MISSING__")
    return out


def _cv_auc(X, y, which):
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    def prep(f):
        o = f.copy()
        for c in cat:
            o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
        return o
    Xp = prep(X)
    oof = np.zeros(len(y))
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                               eval_metric="AUC", random_seed=SEED, verbose=False,
                               thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(Xp.iloc[ti], y.iloc[ti], cat_features=cat))
        oof[vi] = m.predict_proba(Pool(Xp.iloc[vi], cat_features=cat))[:, 1]
    return roc_auc_score(y, oof)


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    tr_d, tr_v = _read("train_drivers"), _read("train_vehicles")
    va_d, va_v = _read("valid_drivers"), _read("valid_vehicles")

    variants = {
        "baseline": [],
        "+time": ["time"],
        "+makemodel": ["makemodel"],
        "+catzone_cat": ["catzone_cat"],
        "+time+makemodel": ["time", "makemodel"],
        "+all": ["time", "makemodel", "catzone_cat"],
    }
    print(f"{'variant':<20}{'CV OOF AUC':>12}", flush=True)
    print("-" * 32, flush=True)
    for name, which in variants.items():
        Xtr = _build(tr_pol, tr_d, tr_v, which)
        Xva = _build(va_pol, va_d, va_v, which)
        X = pd.concat([Xtr, Xva], ignore_index=True)
        auc = _cv_auc(X, y, which)
        flag = "  <-- better" if auc > 0.6991 else ""
        print(f"{name:<20}{auc:>12.4f}{flag}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
