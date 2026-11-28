"""Option 16: are the ensemble models under-trained on the larger refit?

Tuned tree counts were found on ~22k rows but the submission refits on ~29.5k.
Optimal #trees grows with data size, so fixed counts may under-train. CatBoost is
0.8 of the ensemble, so test it first: 5-fold CV comparing the fixed-450 config
against early-stopping (inner split per fold, up to 5000 iters) that picks a
data-appropriate tree count. Also check XGB/LGB with more trees.

Metric: OOF AUC on all labeled data. Current ensemble OOF = 0.6999 (Cat 0.6991).
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from experiments.option2_encoding_xgboost import TUNED, _build_pipeline
from models.generate_tuned_submissions import CATBOOST_TUNED
from models.tree_ensemble_cv import _lgb_frames
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH_CARD_THRESHOLD = 20


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep(frame, cat):
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o


def main():
    tr_pol = _read("train_policy")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    X = pd.concat([train, valid], ignore_index=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    high = [c for c in cat if X[c].nunique() > HIGH_CARD_THRESHOLD]

    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    oof_fix = np.zeros(len(X)); oof_es = np.zeros(len(X))
    oof_xgb = np.zeros(len(X)); oof_xgb_more = np.zeros(len(X))
    oof_lgb = np.zeros(len(X)); oof_lgb_es = np.zeros(len(X))
    best_iters = []
    for k, (ti, vi) in enumerate(folds, 1):
        Xtr, Xva = X.iloc[ti], X.iloc[vi]
        ytr = y.iloc[ti]
        # CatBoost fixed-450
        m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                               eval_metric="AUC", random_seed=SEED, verbose=False,
                               thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(_prep(Xtr, cat), ytr, cat_features=cat))
        oof_fix[vi] = m.predict_proba(Pool(_prep(Xva, cat), cat_features=cat))[:, 1]
        # CatBoost early-stopped (inner split)
        it, ie = train_test_split(np.arange(len(ytr)), test_size=0.15, random_state=SEED, stratify=ytr)
        me = CatBoostClassifier(cat_features=cat, iterations=5000, loss_function="Logloss",
                                eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1,
                                od_type="Iter", od_wait=200, **CATBOOST_TUNED)
        pe = _prep(Xtr, cat)
        me.fit(Pool(pe.iloc[it], ytr.iloc[it], cat_features=cat),
               eval_set=Pool(pe.iloc[ie], ytr.iloc[ie], cat_features=cat), use_best_model=True)
        best_iters.append(me.best_iteration_)
        oof_es[vi] = me.predict_proba(Pool(_prep(Xva, cat), cat_features=cat))[:, 1]
        # XGB fixed (641) vs more trees (1200)
        xm = _build_pipeline(Xtr, high, [c for c in cat if c not in high], num, "frequency", TUNED)
        xm.fit(Xtr, ytr); oof_xgb[vi] = xm.predict_proba(Xva)[:, 1]
        t2 = dict(TUNED); t2["n_estimators"] = 1200
        xm2 = _build_pipeline(Xtr, high, [c for c in cat if c not in high], num, "frequency", t2)
        xm2.fit(Xtr, ytr); oof_xgb_more[vi] = xm2.predict_proba(Xva)[:, 1]
        # LGB fixed 600 vs early-stopped
        ltr, lva, low = _lgb_frames(Xtr, Xva, cat, high)
        lm = lgb.LGBMClassifier(objective="binary", n_estimators=600, learning_rate=0.03,
                                num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                                colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED, n_jobs=-1, verbosity=-1)
        lm.fit(ltr, ytr, categorical_feature=low); oof_lgb[vi] = lm.predict_proba(lva)[:, 1]
        lit = ltr.iloc[it]; lie = ltr.iloc[ie]
        lme = lgb.LGBMClassifier(objective="binary", n_estimators=5000, learning_rate=0.03,
                                 num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED, n_jobs=-1, verbosity=-1)
        lme.fit(lit, ytr.iloc[it], eval_set=[(lie, ytr.iloc[ie])], categorical_feature=low,
                callbacks=[lgb.early_stopping(100, verbose=False)])
        oof_lgb_es[vi] = lme.predict_proba(lva)[:, 1]
        print(f"fold {k}/5 done (cat best_iter {me.best_iteration_})", flush=True)

    A = lambda p: roc_auc_score(y, p)
    print(f"\nCatBoost mean best_iteration (early-stop): {np.mean(best_iters):.0f}", flush=True)
    print(f"CatBoost  fixed-450 OOF: {A(oof_fix):.4f}   early-stopped OOF: {A(oof_es):.4f}", flush=True)
    print(f"XGB       641     OOF: {A(oof_xgb):.4f}   1200-trees   OOF: {A(oof_xgb_more):.4f}", flush=True)
    print(f"LightGBM  600     OOF: {A(oof_lgb):.4f}   early-stopped OOF: {A(oof_lgb_es):.4f}", flush=True)
    # ensemble with best per-model variant at 0.1/0.8/0.1
    best_cat = oof_es if A(oof_es) > A(oof_fix) else oof_fix
    best_xgb = oof_xgb_more if A(oof_xgb_more) > A(oof_xgb) else oof_xgb
    best_lgb = oof_lgb_es if A(oof_lgb_es) > A(oof_lgb) else oof_lgb
    print(f"\nEnsemble 0.1/0.8/0.1 with best variants OOF: "
          f"{A(0.1*best_xgb+0.8*best_cat+0.1*best_lgb):.4f}  (was 0.6999)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
