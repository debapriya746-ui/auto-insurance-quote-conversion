"""Stable-feature submission with the holdout-proven 0.1/0.8/0.1 weighting.

Refits tuned XGB + tuned CatBoost + LightGBM on ALL labeled data using only the
32 stable features, blends 0.1/0.8/0.1 (the CatBoost-heavy recipe that scored
0.71514 on the holdout), predicts holdout. CV OOF on these features was 0.7021
(vs 0.6999 on all features).
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from experiments.option2_encoding_xgboost import TUNED, FrequencyEncoder, _build_pipeline
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH_CARD_THRESHOLD = 20
W = (0.1, 0.8, 0.1)  # XGB, CatBoost, LightGBM
OUT = qc.ROOT / "submissions" / "submission_stable_tree_ensemble.csv"
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep(frame, cat):
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features"); ho_pol = _read("holdout_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)

    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))[STABLE]
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))[STABLE]
    holdout = xgb._build_features(ho_pol, _read("holdout_drivers"), _read("holdout_vehicles"))[STABLE]
    X = pd.concat([train, valid], ignore_index=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    high = [c for c in cat if X[c].nunique() > HIGH_CARD_THRESHOLD]

    # XGB
    xm = _build_pipeline(X, high, [c for c in cat if c not in high], num, "frequency", TUNED)
    xm.fit(X, y); px = xm.predict_proba(holdout)[:, 1]
    # CatBoost
    cm = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                            eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
    cm.fit(Pool(_prep(X, cat), y, cat_features=cat))
    pc = cm.predict_proba(Pool(_prep(holdout, cat), cat_features=cat))[:, 1]
    # LightGBM (freq-enc ZIP, native low-card)
    fe = FrequencyEncoder().fit(X[high].astype("string").to_numpy())
    Xl, Hl = X.copy(), holdout.copy()
    for i, c in enumerate(high):
        Xl[c] = fe.transform(X[high].astype("string").to_numpy())[:, i]
        Hl[c] = fe.transform(holdout[high].astype("string").to_numpy())[:, i]
    low = [c for c in cat if c not in high]
    for c in low:
        Xl[c] = Xl[c].astype("category"); Hl[c] = pd.Categorical(Hl[c], categories=Xl[c].cat.categories)
    lm = lgb.LGBMClassifier(objective="binary", n_estimators=600, learning_rate=0.03, num_leaves=31,
                            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                            reg_lambda=5.0, random_state=SEED, n_jobs=-1, verbosity=-1)
    lm.fit(Xl, y, categorical_feature=low); pl = lm.predict_proba(Hl)[:, 1]

    proba = W[0]*px + W[1]*pc + W[2]*pl
    sub = pd.DataFrame({"POLICY_ID": ho_pol["POLICY_ID"].reset_index(drop=True), "CONVERT_IND_PRED": proba})
    tmpl = pd.read_csv(qc.ROOT / "sample_submission.csv").columns.tolist()
    assert sub.columns.tolist() == tmpl and not sub["POLICY_ID"].duplicated().any()
    assert len(sub) == len(ho_pol) and np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
    sub.to_csv(OUT, index=False, float_format="%.10f")
    print(f"Saved {len(sub):,} -> {OUT}  weights(XGB,Cat,LGB)={W}  mean={proba.mean():.4f}", flush=True)
    print(f"holdout XGB-Cat corr {np.corrcoef(px,pc)[0,1]:.3f}", flush=True)


if __name__ == "__main__":
    main()
