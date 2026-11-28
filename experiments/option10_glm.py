"""Option 10: a properly-specified GLM, and whether it helps in a CatBoost blend.

A GLM won't beat CatBoost alone (trees capture nonlinearity/interactions it can't).
Its only real value is ENSEMBLE DIVERSITY: linear-additive errors differ from
tree errors, so a small GLM weight in a blend can nudge AUC if correlation is low.
GLMs need nonlinearity handed to them, so we add splines on key numerics (age,
credit, price) + one-hot cats + frequency-encoded ZIP + L2 regularization.

Judged on validation vs tuned CatBoost (0.6909) and the best blend weight.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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


def _glm(features):
    cat = features.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in features.columns if c not in cat]
    card = {c: features[c].nunique() for c in cat}
    high = [c for c in cat if card[c] > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if card[c] <= HIGH_CARD_THRESHOLD]
    spline_num = [c for c in SPLINE_NUM if c in num]
    plain_num = [c for c in num if c not in spline_num]
    const = SimpleImputer(strategy="constant", fill_value="__MISSING__")
    pre = ColumnTransformer([
        ("spline", Pipeline([("imp", SimpleImputer(strategy="median")),
                             ("sp", SplineTransformer(n_knots=5, degree=3)),
                             ("sc", StandardScaler())]), spline_num),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), plain_num),
        ("low", Pipeline([("imp", const),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]), low),
        ("high", Pipeline([("imp", const), ("fe", FrequencyEncoder()),
                           ("sc", StandardScaler())]), high),
    ], remainder="drop")
    return Pipeline([("pre", pre),
                     ("lr", LogisticRegression(C=0.3, max_iter=2000, solver="lbfgs"))])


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

    # GLM
    glm = _glm(train)
    glm.fit(train, y)
    p_glm = glm.predict_proba(valid)[:, 1]

    # tuned CatBoost (reference best single model)
    cat = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    tr_c, va_c = _prep(train, cat), _prep(valid, cat)
    i_tr, i_es = train_test_split(np.arange(len(y)), test_size=0.15, random_state=SEED, stratify=y)
    cb = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss",
                            eval_metric="AUC", random_seed=SEED, verbose=False,
                            thread_count=-1, od_type="Iter", od_wait=150, **CATBOOST_TUNED)
    cb.fit(Pool(tr_c.iloc[i_tr], y.iloc[i_tr], cat_features=cat),
           eval_set=Pool(tr_c.iloc[i_es], y.iloc[i_es], cat_features=cat), use_best_model=True)
    p_cat = cb.predict_proba(Pool(va_c, cat_features=cat))[:, 1]

    auc_glm = qc._metrics(vy, p_glm)["auc_roc"]
    auc_cat = qc._metrics(vy, p_cat)["auc_roc"]
    corr = np.corrcoef(p_glm, p_cat)[0, 1]
    print(f"GLM alone AUC:        {auc_glm:.4f}")
    print(f"CatBoost alone AUC:   {auc_cat:.4f}")
    print(f"GLM vs CatBoost corr: {corr:.3f}  (lower = more ensemble value)")

    print(f"\n{'blend w_glm':<14}{'AUC':>9}")
    print("-" * 23)
    for w in (0.0, 0.1, 0.15, 0.2, 0.3, 0.5):
        auc = qc._metrics(vy, (1 - w) * p_cat + w * p_glm)["auc_roc"]
        flag = "  <-- best so far" if auc > auc_cat and w > 0 else ""
        print(f"{w:<14.2f}{auc:>9.4f}{flag}")

    # Does adding XGB (3-way) beat the 2-way CatBoost+GLM blend?
    from experiments.option2_encoding_xgboost import TUNED, _build_pipeline
    num = [c for c in train.columns if c not in cat]
    card = {c: train[c].nunique() for c in cat}
    high = [c for c in cat if card[c] > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if card[c] <= HIGH_CARD_THRESHOLD]
    xm = _build_pipeline(train, high, low, num, "frequency", TUNED)
    xm.fit(train, y)
    p_xgb = xm.predict_proba(valid)[:, 1]
    print("\n3-way blends (w_cat, w_glm, w_xgb):")
    for wc, wg, wx in [(0.85, 0.15, 0.0), (0.7, 0.15, 0.15), (0.6, 0.2, 0.2),
                       (0.65, 0.2, 0.15), (0.5, 0.2, 0.3)]:
        auc = qc._metrics(vy, wc * p_cat + wg * p_glm + wx * p_xgb)["auc_roc"]
        print(f"  cat={wc:.2f} glm={wg:.2f} xgb={wx:.2f} -> AUC {auc:.4f}")


if __name__ == "__main__":
    main()
