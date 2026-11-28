"""Option 8: explicit interaction and ratio features.

Explicit interaction / ratio features that a single-feature view can't capture:
  - VEH_PER_DRIVER          = TOTAL_NUM_VEH / NUM_DRIVERS   (fleet concentration)
  - BUNDLED                 = DISCOUNT_IND * HOME_POLICY_IND (bundled loyalty)
  - PRICE_PER_VEH / _DRIVER = QUOTED_AMT normalized by exposure
  - PRICE_REL_STATE/_COVPKG = QUOTED_AMT / segment-mean price (price-vs-peers,
                              a simple leak-free version of price-relative-to-risk)
  - PRICE_OVER_CREDIT       = QUOTED_AMT / CREDIT_SCORE     (price x credit)

Segment means are computed on TRAIN only (no target used). Judged on the same
validation set with BOTH tuned models. Baselines (val): XGB 0.6846, CatBoost 0.6909.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

from experiments.option2_encoding_xgboost import TUNED, _build_pipeline
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH_CARD_THRESHOLD = 20


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _interactions(policy, state_mean, cov_mean):
    q = policy["QUOTED_AMT"].to_numpy()
    nd = policy["NUM_DRIVERS"].replace(0, np.nan).to_numpy()
    nv = policy["TOTAL_NUM_VEH"].replace(0, np.nan).to_numpy()
    cr = policy["CREDIT_SCORE"].replace(0, np.nan).to_numpy()
    discount = policy["DISCOUNT_IND"].astype("string").str.upper().str.startswith("Y").fillna(False)
    home = policy["HOME_POLICY_IND"].astype("string").str.upper().str.startswith("Y").fillna(False)
    return pd.DataFrame({
        "VEH_PER_DRIVER": nv / nd,
        "BUNDLED": (discount & home).astype(int).to_numpy(),
        "PRICE_PER_VEH": q / nv,
        "PRICE_PER_DRIVER": q / nd,
        "PRICE_REL_STATE": q / policy["STATE_CD"].map(state_mean).to_numpy(),
        "PRICE_REL_COVPKG": q / policy["COV_PKG_TYPE"].map(cov_mean).to_numpy(),
        "PRICE_OVER_CREDIT": q / cr,
    })


def _add(policy, base, state_mean, cov_mean):
    return pd.concat([base.reset_index(drop=True),
                      _interactions(policy, state_mean, cov_mean)], axis=1)


def _xgb_auc(train, valid, y, vy):
    cat = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in train.columns if c not in cat]
    card = {c: train[c].nunique() for c in cat}
    high = [c for c in cat if card[c] > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if card[c] <= HIGH_CARD_THRESHOLD]
    m = _build_pipeline(train, high, low, num, "frequency", TUNED)
    m.fit(train, y)
    return qc._metrics(vy, m.predict_proba(valid)[:, 1])["auc_roc"]


def _cat_auc(train, valid, y, vy):
    cat = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    def prep(f):
        o = f.copy()
        for c in cat:
            o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
        return o
    tr, va = prep(train), prep(valid)
    i_tr, i_es = train_test_split(np.arange(len(y)), test_size=0.15, random_state=SEED, stratify=y)
    m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss",
                           eval_metric="AUC", random_seed=SEED, verbose=False,
                           thread_count=-1, od_type="Iter", od_wait=150, **CATBOOST_TUNED)
    m.fit(Pool(tr.iloc[i_tr], y.iloc[i_tr], cat_features=cat),
          eval_set=Pool(tr.iloc[i_es], y.iloc[i_es], cat_features=cat), use_best_model=True)
    return qc._metrics(vy, m.predict_proba(Pool(va, cat_features=cat))[:, 1])["auc_roc"]


def main():
    tr_pol = _read("train_policy")
    y = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    vy = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)

    state_mean = tr_pol.groupby("STATE_CD")["QUOTED_AMT"].mean()
    cov_mean = tr_pol.groupby("COV_PKG_TYPE")["QUOTED_AMT"].mean()

    base_tr = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    base_va = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    int_tr = _add(tr_pol, base_tr, state_mean, cov_mean)
    int_va = _add(va_pol, base_va, state_mean, cov_mean)
    print(f"Added: {[c for c in int_tr.columns if c not in base_tr.columns]}")

    print(f"\n{'model':<16}{'baseline AUC':>14}{'+interactions':>16}{'delta':>10}")
    print("-" * 56)
    xb, xi = _xgb_auc(base_tr, base_va, y, vy), _xgb_auc(int_tr, int_va, y, vy)
    print(f"{'tuned XGB':<16}{xb:>14.4f}{xi:>16.4f}{xi-xb:>+10.4f}")
    cb, ci = _cat_auc(base_tr, base_va, y, vy), _cat_auc(int_tr, int_va, y, vy)
    print(f"{'tuned CatBoost':<16}{cb:>14.4f}{ci:>16.4f}{ci-cb:>+10.4f}")


if __name__ == "__main__":
    main()
