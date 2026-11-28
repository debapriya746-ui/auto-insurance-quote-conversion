"""Option 6: primary/young-driver features.

The aggregate-only join flattens a household: a 45-yr-old + 17-yr-old average to
"31", which describes no one and drops who the primary driver is and the age
spread. train_xgboost already does this for vehicles (_primary_vehicle_features,
CAR_NO==1) but NOT for drivers. The drivers table has no primary flag, so we use:
  - OLDEST driver  = primary-driver proxy (likely the policyholder)
  - YOUNGEST driver = teen/young-driver risk signal
plus engineered flags (HAS_TEEN_DRIVER, DRIVER_AGE_GAP, ...).

Judged on the same validation set with the best model (tuned XGBoost +
frequency-encoded ZIP). Baseline to beat: 0.6846.
"""

from __future__ import annotations

import pandas as pd

from experiments.option2_encoding_xgboost import TUNED, _build_pipeline
from src import quote_conversion as qc
from src import train_xgboost as xgb

HIGH_CARD_THRESHOLD = 20
PRIMARY_NUM = ["DRIVER_AGE", "SAFETY_RATING", "HIGH_EDU_IND", "COMMUTE_MILES_DAILY",
               "TELEMATICS_OPT_IN", "ACCIDENT_FREE_YRS", "SAFETY_SCORE_ADJ"]
PRIMARY_CAT = ["GENDER", "MARITAL_STATUS", "LIVING_STATUS"]
YOUNG_NUM = ["DRIVER_AGE", "SAFETY_RATING", "TELEMATICS_OPT_IN",
             "ACCIDENT_FREE_YRS", "SAFETY_SCORE_ADJ"]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _extreme_driver(drivers, policy_ids, which, num_cols, cat_cols, prefix):
    d = drivers.dropna(subset=["DRIVER_AGE"]).copy()
    grp = d.groupby("POLICY_ID")["DRIVER_AGE"]
    idx = grp.idxmax() if which == "oldest" else grp.idxmin()
    sel = d.loc[idx].set_index("POLICY_ID")
    cols = num_cols + cat_cols
    sel = sel[cols].reindex(policy_ids)
    sel.columns = [f"{prefix}_{c}" for c in sel.columns]
    return sel.reset_index(drop=True)


def _driver_features(drivers, policy_ids):
    oldest = _extreme_driver(drivers, policy_ids, "oldest", PRIMARY_NUM, PRIMARY_CAT, "PRIMARY_DRIVER")
    youngest = _extreme_driver(drivers, policy_ids, "youngest", YOUNG_NUM, [], "YOUNGEST_DRIVER")
    ages = drivers.groupby("POLICY_ID")["DRIVER_AGE"].agg(["min", "max"]).reindex(policy_ids)
    eng = pd.DataFrame({
        "DRIVER_AGE_GAP": (ages["max"] - ages["min"]).to_numpy(),
        "MIN_DRIVER_AGE": ages["min"].to_numpy(),
        "MAX_DRIVER_AGE": ages["max"].to_numpy(),
        "HAS_TEEN_DRIVER": (ages["min"] < 20).astype("Int64").to_numpy(),
        "HAS_YOUNG_DRIVER": (ages["min"] < 25).astype("Int64").to_numpy(),
        "HAS_SENIOR_DRIVER": (ages["max"] > 70).astype("Int64").to_numpy(),
    })
    return pd.concat([oldest, youngest, eng], axis=1)


def _build(policy, drivers, vehicles):
    base = xgb._build_features(policy, drivers, vehicles).reset_index(drop=True)
    extra = _driver_features(drivers, policy["POLICY_ID"])
    return pd.concat([base, extra], axis=1)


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
    full_tr = _build(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    full_va = _build(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    new_cols = [c for c in full_tr.columns if c not in base_tr.columns]
    print(f"Added {len(new_cols)} driver features:\n  " + ", ".join(new_cols))

    # Lean variant: only genuinely-NEW signal (no age duplicates of existing min/max).
    LEAN = ["DRIVER_AGE_GAP", "HAS_TEEN_DRIVER", "HAS_YOUNG_DRIVER", "HAS_SENIOR_DRIVER",
            "YOUNGEST_DRIVER_SAFETY_RATING", "YOUNGEST_DRIVER_ACCIDENT_FREE_YRS",
            "YOUNGEST_DRIVER_TELEMATICS_OPT_IN", "PRIMARY_DRIVER_SAFETY_RATING",
            "PRIMARY_DRIVER_ACCIDENT_FREE_YRS"]
    lean_tr = pd.concat([base_tr.reset_index(drop=True), full_tr[LEAN]], axis=1)
    lean_va = pd.concat([base_va.reset_index(drop=True), full_va[LEAN]], axis=1)

    base = _eval(base_tr, base_va, y, vy)
    full = _eval(full_tr, full_va, y, vy)
    lean = _eval(lean_tr, lean_va, y, vy)
    print(f"\n{'variant':<34}{'nfeat':>7}{'AUC':>9}{'prec@10':>9}{'lift':>8}")
    print("-" * 67)
    for name, m, n in (("aggregate-only (baseline)", base, base_tr.shape[1]),
                       ("+ all 21 driver features", full, full_tr.shape[1]),
                       ("+ lean driver features", lean, lean_tr.shape[1])):
        print(f"{name:<34}{n:>7}{m['auc_roc']:>9.4f}{m['precision_at_top_decile']:>9.4f}"
              f"{m['top_decile_lift']:>8.3f}")
    print(f"\nAUC delta (all):  {full['auc_roc'] - base['auc_roc']:+.4f}")
    print(f"AUC delta (lean): {lean['auc_roc'] - base['auc_roc']:+.4f}")


if __name__ == "__main__":
    main()
