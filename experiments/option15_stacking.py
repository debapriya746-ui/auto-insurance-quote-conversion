"""Option 15: proper out-of-fold stacking with a regularized meta-learner.

Instead of hand-picked blend weights (0.85 Cat / 0.15 GLM), generate 5-fold
out-of-fold predictions from CatBoost + GLM + XGB on TRAIN, then fit a regularized
logistic meta-learner on those OOF columns. Evaluated on VALIDATION (the honest
judge), because Optuna just showed that optimizing train-CV can overfit. Compared
against simple average and the current 0.85/0.15 blend.

Baselines (validation): CatBoost 0.6909, Cat+0.15GLM 0.6920.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from experiments.option2_encoding_xgboost import TUNED, _build_pipeline
from experiments.option10_glm import _glm
from models.generate_tuned_submissions import CATBOOST_TUNED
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


def _fit_cat(Xtr, ytr, Xval, cat):
    i_tr, i_es = train_test_split(np.arange(len(ytr)), test_size=0.15,
                                  random_state=SEED, stratify=ytr)
    m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss",
                           eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1,
                           od_type="Iter", od_wait=150, **CATBOOST_TUNED)
    m.fit(Pool(Xtr.iloc[i_tr], ytr.iloc[i_tr], cat_features=cat),
          eval_set=Pool(Xtr.iloc[i_es], ytr.iloc[i_es], cat_features=cat), use_best_model=True)
    return m.predict_proba(Pool(Xval, cat_features=cat))[:, 1]


def main():
    tr_pol = _read("train_policy")
    y = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    vy = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)

    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    cat = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in train.columns if c not in cat]
    card = {c: train[c].nunique() for c in cat}
    high = [c for c in cat if card[c] > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if card[c] <= HIGH_CARD_THRESHOLD]
    tr_c = _prep(train, cat)

    oof = np.zeros((len(y), 3))  # cat, glm, xgb
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, y))
    for k, (ti, vi) in enumerate(folds, 1):
        oof[vi, 0] = _fit_cat(tr_c.iloc[ti], y.iloc[ti], tr_c.iloc[vi], cat)
        g = _glm(train.iloc[ti]); g.fit(train.iloc[ti], y.iloc[ti])
        oof[vi, 1] = g.predict_proba(train.iloc[vi])[:, 1]
        xm = _build_pipeline(train.iloc[ti], high, low, num, "frequency", TUNED)
        xm.fit(train.iloc[ti], y.iloc[ti])
        oof[vi, 2] = xm.predict_proba(train.iloc[vi])[:, 1]
        print(f"fold {k}/5 done", flush=True)

    # Full-train base models -> validation predictions
    p_cat = _fit_cat(tr_c, y, _prep(valid, cat), cat)
    g = _glm(train); g.fit(train, y); p_glm = g.predict_proba(valid)[:, 1]
    xm = _build_pipeline(train, high, low, num, "frequency", TUNED); xm.fit(train, y)
    p_xgb = xm.predict_proba(valid)[:, 1]
    V = np.column_stack([p_cat, p_glm, p_xgb])

    a = lambda p: roc_auc_score(vy, p)
    # Meta-learner (regularized logistic on OOF) vs simple baselines
    meta = LogisticRegression(C=1.0, max_iter=1000)
    meta.fit(oof, y)
    p_stack = meta.predict_proba(V)[:, 1]

    print(f"\nOOF AUCs -> cat {roc_auc_score(y,oof[:,0]):.4f}  glm {roc_auc_score(y,oof[:,1]):.4f}  "
          f"xgb {roc_auc_score(y,oof[:,2]):.4f}", flush=True)
    print(f"meta weights (cat,glm,xgb): {meta.coef_[0].round(3)}", flush=True)
    print(f"\n{'method':<34}{'val AUC':>9}", flush=True)
    print("-" * 43, flush=True)
    print(f"{'CatBoost alone':<34}{a(p_cat):>9.4f}", flush=True)
    print(f"{'Cat + 0.15 GLM (current)':<34}{a(0.85*p_cat+0.15*p_glm):>9.4f}", flush=True)
    print(f"{'simple avg (cat,glm,xgb)':<34}{a(V.mean(1)):>9.4f}", flush=True)
    print(f"{'stacking meta-learner':<34}{a(p_stack):>9.4f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
