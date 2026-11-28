"""Seed-averaged stable-32 tree ensemble (variance reduction for the leaderboard).

Individual CatBoost seeds swing ~0.006 AUC. Averaging the stable-32 ensemble over
several seeds locks in the top and cuts holdout variance (~+0.001-0.003 expected).
Recipe: 0.1 XGB / 0.8 CatBoost / 0.1 LightGBM on the 32 stable features, refit on
all labeled data, averaged over 7 seeds.
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

from experiments.option2_encoding_xgboost import TUNED, FrequencyEncoder, _build_pipeline
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

HIGH_CARD_THRESHOLD = 20
W = (0.1, 0.8, 0.1)
SEEDS = [2026, 7, 42, 123, 2025, 99, 777]
OUT = qc.ROOT / "submissions" / "submission_stable_seedavg.csv"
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
    low = [c for c in cat if c not in high]

    # LightGBM frames (freq-enc ZIP once; deterministic across seeds except model seed)
    fe = FrequencyEncoder().fit(X[high].astype("string").to_numpy())
    Xl, Hl = X.copy(), holdout.copy()
    for i, c in enumerate(high):
        Xl[c] = fe.transform(X[high].astype("string").to_numpy())[:, i]
        Hl[c] = fe.transform(holdout[high].astype("string").to_numpy())[:, i]
    for c in low:
        Xl[c] = Xl[c].astype("category"); Hl[c] = pd.Categorical(Hl[c], categories=Xl[c].cat.categories)

    Xpc, Hpc = _prep(X, cat), _prep(holdout, cat)
    blended = []
    for s in SEEDS:
        xm = _build_pipeline(X, high, low, num, "frequency", TUNED)
        xm.named_steps["xgb"].set_params(random_state=s)
        xm.fit(X, y); px = xm.predict_proba(holdout)[:, 1]

        i_tr, i_es = train_test_split(np.arange(len(y)), test_size=0.15, random_state=s, stratify=y)
        cm = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss",
                                eval_metric="AUC", random_seed=s, verbose=False, thread_count=-1,
                                od_type="Iter", od_wait=150, **CATBOOST_TUNED)
        cm.fit(Pool(Xpc.iloc[i_tr], y.iloc[i_tr], cat_features=cat),
               eval_set=Pool(Xpc.iloc[i_es], y.iloc[i_es], cat_features=cat), use_best_model=True)
        pc = cm.predict_proba(Pool(Hpc, cat_features=cat))[:, 1]

        lm = lgb.LGBMClassifier(objective="binary", n_estimators=600, learning_rate=0.03, num_leaves=31,
                                min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                reg_lambda=5.0, random_state=s, n_jobs=-1, verbosity=-1)
        lm.fit(Xl, y, categorical_feature=low); pl = lm.predict_proba(Hl)[:, 1]

        blended.append(W[0]*px + W[1]*pc + W[2]*pl)
        print(f"seed {s}: cat best_iter {cm.best_iteration_}", flush=True)

    proba = np.mean(blended, axis=0)
    sub = pd.DataFrame({"POLICY_ID": ho_pol["POLICY_ID"].reset_index(drop=True), "CONVERT_IND_PRED": proba})
    tmpl = pd.read_csv(qc.ROOT / "sample_submission.csv").columns.tolist()
    assert sub.columns.tolist() == tmpl and not sub["POLICY_ID"].duplicated().any()
    assert len(sub) == len(ho_pol) and np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
    sub.to_csv(OUT, index=False, float_format="%.10f")
    print(f"\nSaved {len(sub):,} -> {OUT}  ({len(SEEDS)} seeds)  mean={proba.mean():.4f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
