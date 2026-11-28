"""Option 3: preserve categorical DISTRIBUTION, not just the mode.

The join aggregates each policy's drivers/vehicles to one row. For true
categoricals we currently keep only `mode` + `nunique`, which discards the mix
(e.g. {M,F,F} -> F). This adds, for each policy, the PROPORTION of drivers /
vehicles at each level (fraction male, fraction married, fraction owned, ...),
which is what mode throws away. Numeric mean/min/max/std are kept as-is (they
already preserve the extremes and spread; binary means are already proportions).

Judged on the same validation set with the best model (tuned XGBoost +
frequency-encoded ZIP). Baseline to beat: 0.6846.
"""

from __future__ import annotations

import pandas as pd

from experiments.option2_encoding_xgboost import TUNED, _build_pipeline
from src import quote_conversion as qc
from src import train_xgboost as xgb

HIGH_CARD_THRESHOLD = 20
DRIVER_DIST_CATS = ["GENDER", "LIVING_STATUS", "MARITAL_STATUS"]
VEHICLE_DIST_CATS = ["OWNERSHIP_TYPE", "COLOR"]  # MAKE excluded: too many levels


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _proportions(related, policy_ids, prefix, cat_cols):
    frames = []
    for col in cat_cols:
        dummies = pd.get_dummies(related[col].astype("string"),
                                 prefix=f"{prefix}_{col}_frac", dummy_na=False)
        dummies["POLICY_ID"] = related["POLICY_ID"].to_numpy()
        frames.append(dummies.groupby("POLICY_ID").mean())
    out = pd.concat(frames, axis=1)
    return out.reindex(policy_ids).reset_index(drop=True)


def _build(policy, drivers, vehicles, dist_cols=None):
    base = xgb._build_features(policy, drivers, vehicles)
    driver_prop = _proportions(drivers, policy["POLICY_ID"], "DRIVER", DRIVER_DIST_CATS)
    vehicle_prop = _proportions(vehicles, policy["POLICY_ID"], "VEHICLE", VEHICLE_DIST_CATS)
    extra = pd.concat([driver_prop, vehicle_prop], axis=1)
    if dist_cols is not None:  # align to training's proportion columns
        extra = extra.reindex(columns=dist_cols, fill_value=0.0)
    out = pd.concat([base.reset_index(drop=True), extra], axis=1)
    return out, (extra.columns.tolist() if dist_cols is None else dist_cols)


def _metrics_for(train, valid, y, vy):
    categorical = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [c for c in train.columns if c not in categorical]
    card = {c: train[c].nunique() for c in categorical}
    high = [c for c in categorical if card[c] > HIGH_CARD_THRESHOLD]
    low = [c for c in categorical if card[c] <= HIGH_CARD_THRESHOLD]
    model = _build_pipeline(train, high, low, numeric, "frequency", TUNED)
    model.fit(train, y)
    return qc._metrics(vy, model.predict_proba(valid)[:, 1])


def main():
    tr_pol = _read("train_policy")
    y = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    vy = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)

    # --- baseline (mode only) ---
    base_tr = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    base_va = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    base = _metrics_for(base_tr, base_va, y, vy)

    # --- with distribution (proportion) features ---
    dist_tr, cols = _build(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    dist_va, _ = _build(va_pol, _read("valid_drivers"), _read("valid_vehicles"), cols)
    print(f"Added {len(cols)} proportion columns:")
    print("  " + ", ".join(cols))
    dist = _metrics_for(dist_tr, dist_va, y, vy)

    print(f"\n{'variant':<34}{'nfeat':>7}{'AUC':>9}{'prec@10':>9}{'lift':>8}{'brier':>9}")
    print("-" * 76)
    for name, m, n in (("mode only (current best)", base, base_tr.shape[1]),
                       ("+ categorical proportions", dist, dist_tr.shape[1])):
        print(f"{name:<34}{n:>7}{m['auc_roc']:>9.4f}{m['precision_at_top_decile']:>9.4f}"
              f"{m['top_decile_lift']:>8.3f}{m['brier_score']:>9.4f}")
    print(f"\nAUC delta: {dist['auc_roc'] - base['auc_roc']:+.4f}")


if __name__ == "__main__":
    main()
