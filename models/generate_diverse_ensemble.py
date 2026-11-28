"""Richer diverse tree ensemble on the stable-32 features.

Current ensemble (XGB+CatBoost+LightGBM) is all gradient-boosted, ~0.94 correlated.
Add genuinely different learners for decorrelated error:
  - ExtraTrees (extremely randomized, bagged)
  - HistGradientBoosting (different GBM implementation)
  - CatBoost-v2 (depth 6, different config/encoding)
Report each model's 5-fold OOF AUC + correlation with CatBoost, test robust blends,
then refit on all labeled data and write a submission. Judged on frozen CV.

Current stable ensemble: OOF 0.7021, holdout 0.71777.
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from experiments.option2_encoding_xgboost import TUNED, FrequencyEncoder, _build_pipeline
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH = 20
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]
OUT = qc.ROOT / "submissions" / "submission_diverse_ensemble.csv"
CAT2 = dict(depth=6, learning_rate=0.04, l2_leaf_reg=5.0, random_strength=1.0,
            bagging_temperature=0.5, border_count=128, min_data_in_leaf=20)


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep_cat(frame, cat):
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o


def _num_transformer(cat, high, num):
    const = SimpleImputer(strategy="constant", fill_value="__MISSING__")
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("low", Pipeline([("imp", const), ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]),
         [c for c in cat if c not in high]),
        ("high", Pipeline([("imp", const), ("fe", FrequencyEncoder())]), high),
    ], remainder="drop")


def _lgb_frames(Xtr, Xva, cat, high):
    fe = FrequencyEncoder().fit(Xtr[high].astype("string").to_numpy())
    tr, va = Xtr.copy(), Xva.copy()
    for i, c in enumerate(high):
        tr[c] = fe.transform(Xtr[high].astype("string").to_numpy())[:, i]
        va[c] = fe.transform(Xva[high].astype("string").to_numpy())[:, i]
    low = [c for c in cat if c not in high]
    for c in low:
        tr[c] = tr[c].astype("category"); va[c] = pd.Categorical(va[c], categories=tr[c].cat.categories)
    return tr, va, low


def _models(Xtr, ytr, Xva, cat, high, num):
    out = {}
    # XGB
    xm = _build_pipeline(Xtr, high, [c for c in cat if c not in high], num, "frequency", TUNED)
    xm.fit(Xtr, ytr); out["xgb"] = xm.predict_proba(Xva)[:, 1]
    # CatBoost x2
    cm = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss", eval_metric="AUC",
                            random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
    cm.fit(Pool(_prep_cat(Xtr, cat), ytr, cat_features=cat))
    out["cat"] = cm.predict_proba(Pool(_prep_cat(Xva, cat), cat_features=cat))[:, 1]
    cm2 = CatBoostClassifier(cat_features=cat, iterations=600, loss_function="Logloss", eval_metric="AUC",
                             random_seed=SEED + 1, verbose=False, thread_count=-1, **CAT2)
    cm2.fit(Pool(_prep_cat(Xtr, cat), ytr, cat_features=cat))
    out["cat2"] = cm2.predict_proba(Pool(_prep_cat(Xva, cat), cat_features=cat))[:, 1]
    # LightGBM
    ltr, lva, low = _lgb_frames(Xtr, Xva, cat, high)
    lm = lgb.LGBMClassifier(objective="binary", n_estimators=600, learning_rate=0.03, num_leaves=31,
                            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                            reg_lambda=5.0, random_state=SEED, n_jobs=-1, verbosity=-1)
    lm.fit(ltr, ytr, categorical_feature=low); out["lgb"] = lm.predict_proba(lva)[:, 1]
    # numeric matrix for ExtraTrees + HistGBM
    pre = _num_transformer(cat, high, num)
    Mtr = pre.fit_transform(Xtr); Mva = pre.transform(Xva)
    et = ExtraTreesClassifier(n_estimators=700, max_features="sqrt", min_samples_leaf=20,
                              n_jobs=-1, random_state=SEED)
    et.fit(Mtr, ytr); out["et"] = et.predict_proba(Mva)[:, 1]
    hg = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.04, max_depth=4,
                                        l2_regularization=5.0, min_samples_leaf=40, random_state=SEED)
    hg.fit(Mtr, ytr); out["hg"] = hg.predict_proba(Mva)[:, 1]
    return out


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features"); ho_pol = _read("holdout_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    X = pd.concat([xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles")),
                   xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))],
                  ignore_index=True)[STABLE]
    holdout = xgb._build_features(ho_pol, _read("holdout_drivers"), _read("holdout_vehicles"))[STABLE]
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    high = [c for c in cat if X[c].nunique() > HIGH]

    keys = ["xgb", "cat", "cat2", "lgb", "et", "hg"]
    oof = {k: np.zeros(len(y)) for k in keys}
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        preds = _models(X.iloc[ti], y.iloc[ti], X.iloc[vi], cat, high, num)
        for k in keys:
            oof[k][vi] = preds[k]
        print("fold done", flush=True)

    print("\nModel OOF AUC and corr with CatBoost:", flush=True)
    for k in keys:
        print(f"  {k:5} AUC {roc_auc_score(y, oof[k]):.4f}   corr(cat) {np.corrcoef(oof[k], oof['cat'])[0,1]:.3f}", flush=True)

    blends = {
        "current (xgb/cat/lgb = .1/.8/.1)": {"xgb": .1, "cat": .8, "lgb": .1},
        "6-model equal-ish (cat-heavy)": {"cat": .45, "cat2": .2, "xgb": .1, "lgb": .1, "hg": .1, "et": .05},
        "cat+cat2+hg+et+xgb+lgb balanced": {"cat": .4, "cat2": .15, "hg": .15, "xgb": .1, "lgb": .1, "et": .1},
    }
    print("\nBlend OOF AUC:", flush=True)
    best = (0, None)
    for name, w in blends.items():
        p = sum(w[k] * oof[k] for k in w)
        a = roc_auc_score(y, p)
        print(f"  {a:.4f}  {name}", flush=True)
        if a > best[0]:
            best = (a, w)
    print(f"\nChosen blend OOF {best[0]:.4f} (current ensemble was 0.7021)", flush=True)

    # refit on all labeled, predict holdout with chosen weights
    full = _models(X, y, holdout, cat, high, num)
    proba = sum(best[1][k] * full[k] for k in best[1])
    sub = pd.DataFrame({"POLICY_ID": ho_pol["POLICY_ID"].reset_index(drop=True), "CONVERT_IND_PRED": proba})
    tmpl = pd.read_csv(qc.ROOT / "sample_submission.csv").columns.tolist()
    assert sub.columns.tolist() == tmpl and not sub["POLICY_ID"].duplicated().any()
    assert len(sub) == len(ho_pol) and np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
    sub.to_csv(OUT, index=False, float_format="%.10f")
    print(f"\nSaved {len(sub):,} -> {OUT}  mean={proba.mean():.4f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
