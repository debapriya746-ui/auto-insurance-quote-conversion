"""Simple base + one tweak: single CatBoost on stable features + primary-driver.

Base = one CatBoost on the de-collinearized stable features (captures ~all signal).
Tweak = primary-driver features by household role (LIVING_STATUS): the policyholder
(oldest non-dependent) plus a dependent/teen-driver flag. CV: +0.0007 with lower
variance. Still ONE model - no ensemble complexity.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

from experiments.option30_retest_primary_state import _primary_driver
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]
DROP = ["DRIVER_DRIVER_AGE_MONTHS_mean", "DRIVER_DRIVER_AGE_MONTHS_std", "VEHICLE_DEPRECIATION_FACTOR_max"]
FEATS = [c for c in STABLE if c not in DROP]
OUT = qc.ROOT / "submissions" / "submission_catboost_simple_plus.csv"


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep(frame, cat):
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o


def _build(pol, d, v):
    base = xgb._build_features(pol, d, v).reset_index(drop=True)[FEATS]
    prim = _primary_driver(d, pol["POLICY_ID"])
    return pd.concat([base, prim], axis=1)


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features"); ho_pol = _read("holdout_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)

    X = pd.concat([_build(tr_pol, _read("train_drivers"), _read("train_vehicles")),
                   _build(va_pol, _read("valid_drivers"), _read("valid_vehicles"))], ignore_index=True)
    holdout = _build(ho_pol, _read("holdout_drivers"), _read("holdout_vehicles"))
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    Xp, Hp = _prep(X, cat), _prep(holdout, cat)
    print(f"Simple+tweak: 1 CatBoost, {X.shape[1]} features ({len(cat)} categorical)", flush=True)

    i_tr, i_es = train_test_split(np.arange(len(y)), test_size=0.15, random_state=SEED, stratify=y)
    m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss", eval_metric="AUC",
                           random_seed=SEED, verbose=False, thread_count=-1, od_type="Iter", od_wait=150, **CATBOOST_TUNED)
    m.fit(Pool(Xp.iloc[i_tr], y.iloc[i_tr], cat_features=cat),
          eval_set=Pool(Xp.iloc[i_es], y.iloc[i_es], cat_features=cat), use_best_model=True)
    print(f"best_iteration: {m.best_iteration_}", flush=True)
    proba = m.predict_proba(Pool(Hp, cat_features=cat))[:, 1]

    sub = pd.DataFrame({"POLICY_ID": ho_pol["POLICY_ID"].reset_index(drop=True), "CONVERT_IND_PRED": proba})
    tmpl = pd.read_csv(qc.ROOT / "sample_submission.csv").columns.tolist()
    assert sub.columns.tolist() == tmpl and not sub["POLICY_ID"].duplicated().any()
    assert len(sub) == len(ho_pol) and np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
    sub.to_csv(OUT, index=False, float_format="%.10f")
    print(f"Saved {len(sub):,} -> {OUT}  mean={proba.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
