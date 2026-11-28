"""Option 11: model-based imputation vs median vs missing-flags.

Tests whether smarter missing-value handling improves AUC:
  GLM   : median imputation (current) vs IterativeImputer (linear model-based)
          vs median + missingness-indicator flags.
  CatBoost: native NaN (current) vs native NaN + missingness-indicator flags.

Judged on validation. Baselines: GLM 0.6720, CatBoost 0.6909.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, MissingIndicator, SimpleImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from experiments.option2_encoding_xgboost import FrequencyEncoder
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH_CARD_THRESHOLD = 20
SPLINE_NUM = ["DRIVER_DRIVER_AGE_mean", "CREDIT_SCORE", "QUOTED_AMT",
              "VEHICLE_VEHICLE_AGE_mean", "VEHICLE_ANNUAL_MILEAGE_mean"]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _glm(features, num_impute, add_flags):
    cat = features.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in features.columns if c not in cat]
    card = {c: features[c].nunique() for c in cat}
    high = [c for c in cat if card[c] > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if card[c] <= HIGH_CARD_THRESHOLD]
    spline_num = [c for c in SPLINE_NUM if c in num]
    plain_num = [c for c in num if c not in spline_num]
    const = SimpleImputer(strategy="constant", fill_value="__MISSING__")

    if num_impute == "median":
        sp_imp = SimpleImputer(strategy="median")
        pl_imp = SimpleImputer(strategy="median")
    else:  # iterative (linear model-based)
        sp_imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=SEED)
        pl_imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=SEED)

    transformers = [
        ("spline", Pipeline([("imp", sp_imp), ("sp", SplineTransformer(n_knots=5, degree=3)),
                             ("sc", StandardScaler())]), spline_num),
        ("num", Pipeline([("imp", pl_imp), ("sc", StandardScaler())]), plain_num),
        ("low", Pipeline([("imp", const),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]), low),
        ("high", Pipeline([("imp", const), ("fe", FrequencyEncoder()), ("sc", StandardScaler())]), high),
    ]
    if add_flags:
        transformers.append(("flags", MissingIndicator(features="missing-only"), num))
    pre = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("pre", pre), ("lr", LogisticRegression(C=0.3, max_iter=2000))])


def _prep(frame, cat):
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o


def main():
    tr_pol = _read("train_policy")
    y = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    vy = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)

    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))

    print("=== GLM imputation variants ===")
    for label, imp, flags in (("median (current)", "median", False),
                              ("iterative/linear", "iterative", False),
                              ("median + missing flags", "median", True)):
        m = _glm(train, imp, flags)
        m.fit(train, y)
        auc = qc._metrics(vy, m.predict_proba(valid)[:, 1])["auc_roc"]
        print(f"  {label:<32} AUC {auc:.4f}")

    print("\n=== CatBoost: native NaN vs + missing flags ===")
    cat = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in train.columns if c not in cat]

    def cat_auc(use_flags):
        tr, va = _prep(train, cat), _prep(valid, cat)
        if use_flags:
            mi = MissingIndicator(features="all")
            fl_tr = pd.DataFrame(mi.fit_transform(train[num]).astype(int),
                                 columns=[f"{c}_isna" for c in num])
            fl_va = pd.DataFrame(mi.transform(valid[num]).astype(int),
                                 columns=[f"{c}_isna" for c in num])
            keep = [c for c in fl_tr.columns if fl_tr[c].nunique() > 1]
            tr = pd.concat([tr.reset_index(drop=True), fl_tr[keep]], axis=1)
            va = pd.concat([va.reset_index(drop=True), fl_va[keep]], axis=1)
        i_tr, i_es = train_test_split(np.arange(len(y)), test_size=0.15, random_state=SEED, stratify=y)
        m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss",
                               eval_metric="AUC", random_seed=SEED, verbose=False,
                               thread_count=-1, od_type="Iter", od_wait=150, **CATBOOST_TUNED)
        m.fit(Pool(tr.iloc[i_tr], y.iloc[i_tr], cat_features=cat),
              eval_set=Pool(tr.iloc[i_es], y.iloc[i_es], cat_features=cat), use_best_model=True)
        return qc._metrics(vy, m.predict_proba(Pool(va, cat_features=cat))[:, 1])["auc_roc"]

    print(f"  native NaN (current)    AUC {cat_auc(False):.4f}")
    print(f"  + missing flags         AUC {cat_auc(True):.4f}")


if __name__ == "__main__":
    main()
