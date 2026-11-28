"""Option 5: CatBoost as a diverse learner, plus an XGBoost+CatBoost ensemble.

CatBoost encodes categoricals with ordered target statistics (leak-free by
construction) -- a different mechanism than one-hot / frequency / LightGBM-native.
It gets the raw categoricals (modes, MAKE, ZIP). Early stopping uses an internal
split of TRAIN only, so validation stays a clean judge. We also check whether a
rank-average ensemble of the tuned XGBoost and CatBoost beats either alone.

Baseline to beat: validation AUC 0.6846 (tuned XGB + freq-enc ZIP).
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split

from experiments.option2_encoding_xgboost import TUNED, _build_pipeline
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH_CARD_THRESHOLD = 20


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep_cat(frame, cat_cols):
    out = frame.copy()
    for c in cat_cols:
        out[c] = out[c].astype("object").where(out[c].notna(), "__MISSING__").astype(str)
    return out


def _xgb_proba(train, valid, y):
    cat = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in train.columns if c not in cat]
    card = {c: train[c].nunique() for c in cat}
    high = [c for c in cat if card[c] > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if card[c] <= HIGH_CARD_THRESHOLD]
    model = _build_pipeline(train, high, low, num, "frequency", TUNED)
    model.fit(train, y)
    return model.predict_proba(valid)[:, 1]


def _catboost_proba(train, valid, y):
    cat_cols = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    tr = _prep_cat(train, cat_cols)
    va = _prep_cat(valid, cat_cols)
    idx_tr, idx_es = train_test_split(np.arange(len(y)), test_size=0.15,
                                      random_state=SEED, stratify=y)
    model = CatBoostClassifier(
        iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=6.0,
        loss_function="Logloss", eval_metric="AUC", random_seed=SEED,
        od_type="Iter", od_wait=100, verbose=False,
    )
    model.fit(
        Pool(tr.iloc[idx_tr], y.iloc[idx_tr], cat_features=cat_cols),
        eval_set=Pool(tr.iloc[idx_es], y.iloc[idx_es], cat_features=cat_cols),
        use_best_model=True,
    )
    return model.predict_proba(Pool(va, cat_features=cat_cols))[:, 1], model.best_iteration_


def _lgbm_proba(train, valid, y):
    cat_cols = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    tr, va = train.copy(), valid.copy()
    for c in cat_cols:
        tr[c] = tr[c].astype("category")
        va[c] = pd.Categorical(va[c], categories=tr[c].cat.categories)
    model = lgb.LGBMClassifier(
        objective="binary", n_estimators=641, learning_rate=0.0215, num_leaves=15,
        min_child_samples=40, subsample=0.9, subsample_freq=1, colsample_bytree=0.7,
        reg_lambda=10.0, random_state=SEED, n_jobs=-1, verbosity=-1,
    )
    model.fit(tr, y, categorical_feature=cat_cols)
    return model.predict_proba(va)[:, 1]


def main():
    tr_pol = _read("train_policy")
    y = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    vy = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)

    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))

    p_xgb = _xgb_proba(train, valid, y)
    p_cat, best_it = _catboost_proba(train, valid, y)
    p_lgb = _lgbm_proba(train, valid, y)
    print(f"CatBoost best_iteration: {best_it}")
    print(f"corr XGB-Cat={np.corrcoef(p_xgb,p_cat)[0,1]:.3f}  "
          f"XGB-LGB={np.corrcoef(p_xgb,p_lgb)[0,1]:.3f}  "
          f"Cat-LGB={np.corrcoef(p_cat,p_lgb)[0,1]:.3f}")

    def ravg(*ps):
        return sum(rankdata(p) for p in ps) / (len(ps) * len(ps[0]))

    rows = {
        "tuned XGB + freq-enc ZIP (best)": qc._metrics(vy, p_xgb),
        "CatBoost (native categoricals)": qc._metrics(vy, p_cat),
        "tuned LightGBM": qc._metrics(vy, p_lgb),
        "Ensemble XGB+Cat (rank avg)": qc._metrics(vy, ravg(p_xgb, p_cat)),
        "Ensemble XGB+Cat+LGB (rank avg)": qc._metrics(vy, ravg(p_xgb, p_cat, p_lgb)),
    }
    print(f"\n{'model':<36}{'AUC':>9}{'prec@10':>9}{'lift':>8}")
    print("-" * 62)
    for name, m in rows.items():
        print(f"{name:<36}{m['auc_roc']:>9.4f}{m['precision_at_top_decile']:>9.4f}"
              f"{m['top_decile_lift']:>8.3f}")


if __name__ == "__main__":
    main()
