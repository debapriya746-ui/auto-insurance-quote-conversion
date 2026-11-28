"""Tree ensemble chosen by cross-validation (not the misleading single split).

Leaderboard feedback: CatBoost+GLM (best on validation) scored WORSE on holdout
than the XGB+CatBoost tree ensemble. The single validation split is not holdout-
predictive, so we switch to 5-fold CV on ALL labeled data (train+validation) and
build a TREE ensemble: tuned XGB (freq-enc ZIP) + tuned CatBoost + LightGBM
(freq-enc ZIP so it doesn't re-overfit ZIP as a native category).

Reports OOF (cross-validated) AUC per model and for weight combinations, picks the
best robust weights, then refits on all labeled data and writes the submission.
"""

from __future__ import annotations

import itertools
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.option2_encoding_xgboost import TUNED, FrequencyEncoder, _build_pipeline
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH_CARD_THRESHOLD = 20
OUT = qc.ROOT / "submissions" / "submission_tree_ensemble_cv.csv"


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep_cat(frame, cat):
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o


def _lgb_frames(train, valid, cat, high):
    """Freq-encode ZIP (high-card); native category dtype for the rest."""
    fe = FrequencyEncoder().fit(train[high].astype("string").to_numpy())
    tr, va = train.copy(), valid.copy()
    for i, c in enumerate(high):
        tr[c] = fe.transform(train[high].astype("string").to_numpy())[:, i]
        va[c] = fe.transform(valid[high].astype("string").to_numpy())[:, i]
    low = [c for c in cat if c not in high]
    for c in low:
        tr[c] = tr[c].astype("category")
        va[c] = pd.Categorical(va[c], categories=tr[c].cat.categories)
    return tr, va, low


def _lgb_model():
    return lgb.LGBMClassifier(objective="binary", n_estimators=600, learning_rate=0.03,
                              num_leaves=31, min_child_samples=40, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                              random_state=SEED, n_jobs=-1, verbosity=-1)


def _fit_models(Xtr, ytr, Xval, cat, high, num):
    # XGB (pipeline: freq-enc ZIP + one-hot low-card + tuned params)
    xm = _build_pipeline(Xtr, high, [c for c in cat if c not in high], num, "frequency", TUNED)
    xm.fit(Xtr, ytr)
    p_xgb = xm.predict_proba(Xval)[:, 1]
    # CatBoost (tuned, native cats, fixed iters for CV speed)
    cm = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                            eval_metric="AUC", random_seed=SEED, verbose=False,
                            thread_count=-1, **CATBOOST_TUNED)
    cm.fit(Pool(_prep_cat(Xtr, cat), ytr, cat_features=cat))
    p_cat = cm.predict_proba(Pool(_prep_cat(Xval, cat), cat_features=cat))[:, 1]
    # LightGBM (freq-enc ZIP, native low-card)
    ltr, lva, low = _lgb_frames(Xtr, Xval, cat, high)
    lm = _lgb_model(); lm.fit(ltr, ytr, categorical_feature=low)
    p_lgb = lm.predict_proba(lva)[:, 1]
    return p_xgb, p_cat, p_lgb


def main():
    tr_pol = _read("train_policy")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    ho_pol = _read("holdout_features")

    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    holdout = xgb._build_features(ho_pol, _read("holdout_drivers"), _read("holdout_vehicles"))

    X = pd.concat([train, valid], ignore_index=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    high = [c for c in cat if X[c].nunique() > HIGH_CARD_THRESHOLD]
    print(f"Labeled rows: {len(X):,}; high-card (freq-enc): {high}", flush=True)

    # ---- 5-fold OOF on all labeled data ----
    oof = np.zeros((len(X), 3))
    for k, (ti, vi) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y), 1):
        px, pc, pl = _fit_models(X.iloc[ti], y.iloc[ti], X.iloc[vi], cat, high, num)
        oof[vi, 0], oof[vi, 1], oof[vi, 2] = px, pc, pl
        print(f"fold {k}/5 done", flush=True)

    aucs = {n: roc_auc_score(y, oof[:, i]) for i, n in enumerate(["XGB", "CatBoost", "LightGBM"])}
    print("\nCV OOF AUC per model:", {k: round(v, 4) for k, v in aucs.items()}, flush=True)

    # ---- weight search on OOF (coarse simplex, step 0.1) ----
    best = (0, None)
    for wx, wc in itertools.product(np.arange(0, 1.01, 0.1), repeat=2):
        wl = 1 - wx - wc
        if wl < -1e-9 or wl > 1 + 1e-9:
            continue
        p = wx * oof[:, 0] + wc * oof[:, 1] + wl * oof[:, 2]
        a = roc_auc_score(y, p)
        if a > best[0]:
            best = (a, (round(wx, 1), round(wc, 1), round(wl, 1)))
    eq = roc_auc_score(y, oof.mean(1))
    print(f"Equal-weight OOF AUC: {eq:.4f}", flush=True)
    print(f"Best OOF weights (XGB,Cat,LGB)={best[1]}  OOF AUC={best[0]:.4f}", flush=True)

    # Robust choice: if best is extreme (a single model), fall back to equal weights.
    wx, wc, wl = best[1]
    if max(best[1]) >= 0.9:
        wx, wc, wl = 1/3, 1/3, 1/3
        print("Best weights too extreme; using equal weights for robustness.", flush=True)

    # ---- refit on ALL labeled data, predict holdout ----
    px, pc, pl = _fit_models(X, y, holdout, cat, high, num)
    proba = wx * px + wc * pc + wl * pl
    sub = pd.DataFrame({"POLICY_ID": ho_pol["POLICY_ID"].reset_index(drop=True),
                        "CONVERT_IND_PRED": proba})
    tmpl = pd.read_csv(qc.ROOT / "sample_submission.csv").columns.tolist()
    assert sub.columns.tolist() == tmpl and not sub["POLICY_ID"].duplicated().any()
    assert len(sub) == len(ho_pol) and np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
    sub.to_csv(OUT, index=False, float_format="%.10f")
    (qc.ROOT / "configs" / "tree_ensemble_weights.json").write_text(
        json.dumps({"weights_xgb_cat_lgb": [wx, wc, wl], "oof_auc": aucs,
                    "oof_best": best[0], "oof_equal": eq}, indent=2))
    print(f"\nSaved {len(sub):,} -> {OUT}  weights(XGB,Cat,LGB)=({wx:.2f},{wc:.2f},{wl:.2f})  "
          f"mean={proba.mean():.4f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
