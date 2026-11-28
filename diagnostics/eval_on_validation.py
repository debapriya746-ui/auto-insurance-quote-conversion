"""Apples-to-apples validation comparison: fixed LightGBM vs XGBoost primary-vehicle.

Both models are trained on the training set and scored on the SAME validation set
using the same metrics, so the numbers are directly comparable (unlike the live
leaderboard, which scores holdout). This tells us which approach to back before
spending a leaderboard submission.
"""

from __future__ import annotations

import pandas as pd

from src import quote_conversion as qc
from src import train_xgboost as xgb


def _load(split):
    if split == "train":
        pol = pd.read_csv(qc.FILES["train_policy"])
        drv = pd.read_csv(qc.FILES["train_drivers"])
        veh = pd.read_csv(qc.FILES["train_vehicles"])
        y = pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int)
        return pol, drv, veh, y
    pol = pd.read_csv(qc.FILES["valid_features"])
    drv = pd.read_csv(qc.FILES["valid_drivers"])
    veh = pd.read_csv(qc.FILES["valid_vehicles"])
    tgt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y = tgt.reindex(pol["POLICY_ID"]).astype(int)
    return pol, drv, veh, y


def _proba_lightgbm(tr, va):
    tr_pol, tr_drv, tr_veh, tr_y = tr
    va_pol, va_drv, va_veh, va_y = va
    hold = pd.read_csv(qc.FILES["holdout_features"])
    train = qc._features(tr_pol, tr_drv, tr_veh)
    valid = qc._features(va_pol, va_drv, va_veh)
    holdout = qc._features(hold, pd.read_csv(qc.FILES["holdout_drivers"]),
                           pd.read_csv(qc.FILES["holdout_vehicles"]))
    y = tr_y.reindex(train["POLICY_ID"]).reset_index(drop=True)
    for f in (train, valid, holdout):
        f.drop(columns="POLICY_ID", inplace=True)
    train, valid, holdout, _, _ = qc._prepare_categories(train, valid, holdout)
    model = qc._gbm_model()
    model.fit(train, y)
    return model.predict_proba(valid)[:, 1]


def _proba_xgboost(tr, va):
    tr_pol, tr_drv, tr_veh, tr_y = tr
    va_pol, va_drv, va_veh, va_y = va
    for df in (tr_pol, tr_drv, tr_veh, va_pol, va_drv, va_veh):
        df["POLICY_ID"] = df["POLICY_ID"].astype("string")
    train = xgb._build_features(tr_pol, tr_drv, tr_veh)
    valid = xgb._build_features(va_pol, va_drv, va_veh)
    y = tr_y.reset_index(drop=True)
    model = xgb._make_model(train)
    model.fit(train, y)
    return model.predict_proba(valid)[:, 1]


def eval_lightgbm(tr, va):
    tr_pol, tr_drv, tr_veh, tr_y = tr
    va_pol, va_drv, va_veh, va_y = va
    hold = pd.read_csv(qc.FILES["holdout_features"])
    train = qc._features(tr_pol, tr_drv, tr_veh)
    valid = qc._features(va_pol, va_drv, va_veh)
    holdout = qc._features(hold, pd.read_csv(qc.FILES["holdout_drivers"]),
                           pd.read_csv(qc.FILES["holdout_vehicles"]))
    y = tr_y.reindex(train["POLICY_ID"]).reset_index(drop=True)
    vy = va_y.reset_index(drop=True)
    for f in (train, valid, holdout):
        f.drop(columns="POLICY_ID", inplace=True)
    train, valid, holdout, _, _ = qc._prepare_categories(train, valid, holdout)
    model = qc._gbm_model()
    model.fit(train, y)
    proba = model.predict_proba(valid)[:, 1]
    return qc._metrics(vy, proba), train.shape[1]


def eval_xgboost(tr, va):
    tr_pol, tr_drv, tr_veh, tr_y = tr
    va_pol, va_drv, va_veh, va_y = va
    # train_xgboost reads POLICY_ID as string; match that for the mode/merge logic.
    for df in (tr_pol, tr_drv, tr_veh, va_pol, va_drv, va_veh):
        df["POLICY_ID"] = df["POLICY_ID"].astype("string")
    train = xgb._build_features(tr_pol, tr_drv, tr_veh)
    valid = xgb._build_features(va_pol, va_drv, va_veh)
    if train.columns.tolist() != valid.columns.tolist():
        raise ValueError("train/valid feature columns differ for XGBoost build")
    y = tr_y.reset_index(drop=True)
    vy = va_y.reset_index(drop=True)
    model = xgb._make_model(train)
    model.fit(train, y)
    proba = model.predict_proba(valid)[:, 1]
    return qc._metrics(vy, proba), train.shape[1]


def main():
    import numpy as np
    from scipy.stats import rankdata

    vy = _load("valid")[3].reset_index(drop=True)

    p_lgb = _proba_lightgbm(_load("train"), _load("valid"))
    p_xgb = _proba_xgboost(_load("train"), _load("valid"))
    # Rank-average is scale-robust and ideal for an AUC-scored ensemble.
    rank_avg = (rankdata(p_lgb) + rankdata(p_xgb)) / (2 * len(p_lgb))

    rows = {
        "LightGBM (fixed, no ZIP/MAKE_MODEL)": qc._metrics(vy, p_lgb),
        "XGBoost (primary-vehicle)": qc._metrics(vy, p_xgb),
        "Ensemble (mean prob)": qc._metrics(vy, (p_lgb + p_xgb) / 2),
        "Ensemble (rank average)": qc._metrics(vy, rank_avg),
    }
    corr = np.corrcoef(p_lgb, p_xgb)[0, 1]
    print(f"\nLightGBM vs XGBoost prediction correlation: {corr:.3f}")
    print(f"\n{'model':<40}{'AUC':>9}{'prec@10':>9}{'lift':>8}{'brier':>9}")
    print("-" * 75)
    for name, m in rows.items():
        print(f"{name:<40}{m['auc_roc']:>9.4f}{m['precision_at_top_decile']:>9.4f}"
              f"{m['top_decile_lift']:>8.3f}{m['brier_score']:>9.4f}")


if __name__ == "__main__":
    main()
