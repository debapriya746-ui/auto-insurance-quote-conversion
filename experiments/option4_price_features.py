"""Option 4: price-competitiveness features (the usual dominant conversion driver).

Raw QUOTED_AMT is in the model, but conversion depends on whether the price is
high/low FOR THIS CUSTOMER'S PROFILE. We build a leak-free "expected premium":
an XGB regressor predicting log(QUOTED_AMT) from risk/coverage features (never
the conversion target). The residual = actual - expected = how much more/less
expensive than typical. Out-of-fold on train (cross_val_predict) so the residual
is unbiased for the conversion model; full-fit for valid/holdout.

Added features: price_residual, price_ratio, log_quoted, quoted_per_vehicle,
quoted_per_driver. Judged on the same validation set with the best conversion
model (tuned XGBoost + frequency-encoded ZIP). Baseline: 0.6846.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from experiments.option2_encoding_xgboost import TUNED, FrequencyEncoder, _build_pipeline
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH_CARD_THRESHOLD = 20
PRICE_COLS = ["QUOTED_AMT"]  # dropped from the premium-model inputs (it's the target)


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _premium_pipeline(features):
    cat = features.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in features.columns if c not in cat]
    card = {c: features[c].nunique() for c in cat}
    high = [c for c in cat if card[c] > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if card[c] <= HIGH_CARD_THRESHOLD]
    const = SimpleImputer(strategy="constant", fill_value="__MISSING__")
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("low", Pipeline([("imp", const),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]), low),
        ("high", Pipeline([("imp", const), ("fe", FrequencyEncoder())]), high),
    ], remainder="drop")
    reg = XGBRegressor(objective="reg:squarederror", n_estimators=600, max_depth=5,
                       learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                       reg_lambda=5.0, random_state=SEED, n_jobs=-1, tree_method="hist")
    return Pipeline([("pre", pre), ("reg", reg)])


def _add_price_features(base, policy, resid, ratio):
    out = base.copy()
    q = policy["QUOTED_AMT"].to_numpy()
    out["PRICE_RESIDUAL"] = resid
    out["PRICE_RATIO"] = ratio
    out["LOG_QUOTED"] = np.log1p(q)
    out["QUOTED_PER_VEHICLE"] = q / policy["TOTAL_NUM_VEH"].replace(0, np.nan).to_numpy()
    out["QUOTED_PER_DRIVER"] = q / policy["NUM_DRIVERS"].replace(0, np.nan).to_numpy()
    return out


def _eval(train, valid, y, vy):
    cat = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in train.columns if c not in cat]
    card = {c: train[c].nunique() for c in cat}
    high = [c for c in cat if card[c] > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if card[c] <= HIGH_CARD_THRESHOLD]
    model = _build_pipeline(train, high, low, num, "frequency", TUNED)
    model.fit(train, y)
    return qc._metrics(vy, model.predict_proba(valid)[:, 1])


def main():
    tr_pol = _read("train_policy")
    y = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    vy = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)

    base_tr = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    base_va = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))

    # --- expected-premium model (leak-free; target is price, not conversion) ---
    prem_tr = base_tr.drop(columns=PRICE_COLS)
    prem_va = base_va.drop(columns=PRICE_COLS)
    logprice_tr = np.log1p(tr_pol["QUOTED_AMT"].to_numpy())
    logprice_va = np.log1p(va_pol["QUOTED_AMT"].to_numpy())

    # Fit the premium model only where the price label is known; leave the
    # residual/ratio NaN for the rest (the conversion model handles NaN).
    mask = np.isfinite(logprice_tr)
    pipe = _premium_pipeline(prem_tr)
    oof_sub = cross_val_predict(pipe, prem_tr[mask], logprice_tr[mask],
                                cv=KFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
    pipe.fit(prem_tr[mask], logprice_tr[mask])
    pred_va = pipe.predict(prem_va)

    oof = np.full_like(logprice_tr, np.nan)
    oof[mask] = oof_sub
    r2_oof = 1 - np.var(logprice_tr[mask] - oof_sub) / np.var(logprice_tr[mask])
    print(f"Expected-premium model OOF R^2 (log price): {r2_oof:.3f} "
          f"(fit on {mask.sum():,} of {len(mask):,} rows with known price)")

    resid_tr = logprice_tr - oof
    resid_va = logprice_va - pred_va
    with np.errstate(invalid="ignore"):
        ratio_tr = tr_pol["QUOTED_AMT"].to_numpy() / np.expm1(oof)
        ratio_va = va_pol["QUOTED_AMT"].to_numpy() / np.expm1(pred_va)

    price_tr = _add_price_features(base_tr, tr_pol, resid_tr, ratio_tr)
    price_va = _add_price_features(base_va, va_pol, resid_va, ratio_va)

    base = _eval(base_tr, base_va, y, vy)
    priced = _eval(price_tr, price_va, y, vy)

    print(f"\n{'variant':<34}{'nfeat':>7}{'AUC':>9}{'prec@10':>9}{'lift':>8}{'brier':>9}")
    print("-" * 76)
    for name, m, n in (("best so far (no price feats)", base, base_tr.shape[1]),
                       ("+ price competitiveness", priced, price_tr.shape[1])):
        print(f"{name:<34}{n:>7}{m['auc_roc']:>9.4f}{m['precision_at_top_decile']:>9.4f}"
              f"{m['top_decile_lift']:>8.3f}{m['brier_score']:>9.4f}")
    print(f"\nAUC delta: {priced['auc_roc'] - base['auc_roc']:+.4f}")


if __name__ == "__main__":
    main()
