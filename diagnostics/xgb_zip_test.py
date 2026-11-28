"""Does dropping ZIP_CD also help the XGBoost model's validation AUC?

The XGBoost model regularizes ZIP_CD via one-hot min_frequency=10 but still keeps
it. Since most ZIP levels survive that threshold, it may still overfit. Test it
on the same validation set, with and without ZIP_CD.
"""

from __future__ import annotations

import pandas as pd

from src import quote_conversion as qc
from src import train_xgboost as xgb


def _load(split):
    if split == "train":
        pol = pd.read_csv(qc.FILES["train_policy"], dtype={"POLICY_ID": "string"})
        drv = pd.read_csv(qc.FILES["train_drivers"], dtype={"POLICY_ID": "string"})
        veh = pd.read_csv(qc.FILES["train_vehicles"], dtype={"POLICY_ID": "string"})
        y = pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
        return pol, drv, veh, y
    pol = pd.read_csv(qc.FILES["valid_features"], dtype={"POLICY_ID": "string"})
    drv = pd.read_csv(qc.FILES["valid_drivers"], dtype={"POLICY_ID": "string"})
    veh = pd.read_csv(qc.FILES["valid_vehicles"], dtype={"POLICY_ID": "string"})
    tgt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y = tgt.reindex(pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    return pol, drv, veh, y


def run(drop_zip: bool):
    tr_pol, tr_drv, tr_veh, y = _load("train")
    va_pol, va_drv, va_veh, vy = _load("valid")
    train = xgb._build_features(tr_pol, tr_drv, tr_veh)
    valid = xgb._build_features(va_pol, va_drv, va_veh)
    if drop_zip:
        train = train.drop(columns=["ZIP_CD"])
        valid = valid.drop(columns=["ZIP_CD"])
    model = xgb._make_model(train)
    model.fit(train, y)
    proba = model.predict_proba(valid)[:, 1]
    return qc._metrics(vy, proba), train.shape[1]


def main():
    keep, n_keep = run(drop_zip=False)
    drop, n_drop = run(drop_zip=True)
    print(f"\n{'XGBoost variant':<28}{'nfeat':>7}{'AUC':>9}{'prec@10':>9}{'lift':>8}{'brier':>9}")
    print("-" * 70)
    for name, (m, n) in (("keep ZIP_CD", (keep, n_keep)), ("drop ZIP_CD", (drop, n_drop))):
        print(f"{name:<28}{n:>7}{m['auc_roc']:>9.4f}{m['precision_at_top_decile']:>9.4f}"
              f"{m['top_decile_lift']:>8.3f}{m['brier_score']:>9.4f}")
    print(f"\nAUC delta (drop - keep): {drop['auc_roc'] - keep['auc_roc']:+.4f}")


if __name__ == "__main__":
    main()
