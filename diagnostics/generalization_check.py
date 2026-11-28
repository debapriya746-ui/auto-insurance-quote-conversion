"""Generalization / leakage check for the two dominant categorical features.

ZIP_CD (44% of gain) and VEHICLE_MAKE_MODEL_mode (33%) together drive ~77% of
the model. Both are high-cardinality, so the risk is that LightGBM memorizes
rare levels that won't recur on validation/holdout. This script quantifies that:

  1. Cardinality and unseen-level coverage across train / valid / holdout.
  2. How much of the data sits in rare (thinly-supported) levels.
  3. Whether the per-level conversion signal actually SURVIVES from train to
     validation -- raw vs smoothed target encoding, overall and split by how
     well-supported the level is in training.

Prints a verdict per feature. Read-only; writes nothing.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score

from src.quote_conversion import FILES, _mode


def _make_model_mode(vehicles_path) -> pd.Series:
    vehicles = pd.read_csv(vehicles_path)
    mode = vehicles.groupby("POLICY_ID")["MAKE_MODEL"].agg(_mode)
    mode.name = "VEHICLE_MAKE_MODEL_mode"
    return mode


def _build(feature: str):
    """Return (train_df, valid_df) each with columns [level, y] for `feature`."""
    train_pol = pd.read_csv(FILES["train_policy"])
    valid_pol = pd.read_csv(FILES["valid_features"])
    valid_tgt = pd.read_csv(FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]

    if feature == "ZIP_CD":
        train = pd.DataFrame(
            {"level": train_pol["ZIP_CD"].astype("string"),
             "y": train_pol["CONVERT_IND"].astype(int)}
        )
        valid = pd.DataFrame(
            {"POLICY_ID": valid_pol["POLICY_ID"],
             "level": valid_pol["ZIP_CD"].astype("string")}
        )
    elif feature == "VEHICLE_MAKE_MODEL_mode":
        tr_mode = _make_model_mode(FILES["train_vehicles"])
        va_mode = _make_model_mode(FILES["valid_vehicles"])
        train = pd.DataFrame(
            {"level": train_pol["POLICY_ID"].map(tr_mode).astype("string"),
             "y": train_pol["CONVERT_IND"].astype(int)}
        )
        valid = pd.DataFrame(
            {"POLICY_ID": valid_pol["POLICY_ID"],
             "level": valid_pol["POLICY_ID"].map(va_mode).astype("string")}
        )
    else:
        raise ValueError(feature)

    valid["y"] = valid["POLICY_ID"].map(valid_tgt).astype(int)
    return train, valid.drop(columns="POLICY_ID")


def _coverage(feature: str, train, valid):
    hold_pol = pd.read_csv(FILES["holdout_features"])
    if feature == "ZIP_CD":
        hold_levels = hold_pol["ZIP_CD"].astype("string")
    else:
        hold_levels = hold_pol["POLICY_ID"].map(_make_model_mode(FILES["holdout_vehicles"])).astype("string")

    tr_levels = set(train["level"].dropna().unique())
    print(f"\n{'='*70}\n{feature}\n{'='*70}")
    print(f"Distinct levels  -> train: {len(tr_levels):,} | "
          f"valid: {valid['level'].nunique():,} | holdout: {hold_levels.nunique():,}")
    print(f"Train rows per level: median={train.groupby('level').size().median():.0f}, "
          f"mean={train.groupby('level').size().mean():.1f}")

    va_unseen = (~valid["level"].isin(tr_levels)).mean()
    ho_unseen = (~hold_levels.isin(tr_levels)).mean()
    print(f"Rows with a level UNSEEN in training -> valid: {va_unseen:.1%} | "
          f"holdout: {ho_unseen:.1%}")

    support = train.groupby("level").size()
    for thresh in (1, 5, 10):
        rare = support[support <= thresh].index
        share_levels = len(rare) / len(support)
        share_rows = train["level"].isin(rare).mean()
        print(f"Levels with <= {thresh:>2} train rows: {len(rare):,} "
              f"({share_levels:.0%} of levels, {share_rows:.1%} of train rows)")
    return va_unseen


def _signal_survival(train, valid, min_support=20):
    """Does per-level conversion rate learned on train predict on validation?"""
    prior = train["y"].mean()
    stats = train.groupby("level")["y"].agg(["mean", "size"])

    # Raw mapping (pure memorization) vs smoothed (shrunk toward prior).
    raw_map = stats["mean"]
    k = 20.0  # smoothing strength
    smooth_map = (stats["mean"] * stats["size"] + prior * k) / (stats["size"] + k)

    valid = valid.copy()
    valid["raw"] = valid["level"].map(raw_map).fillna(prior)
    valid["smooth"] = valid["level"].map(smooth_map).fillna(prior)
    valid["train_support"] = valid["level"].map(stats["size"]).fillna(0)

    auc_raw = roc_auc_score(valid["y"], valid["raw"])
    auc_smooth = roc_auc_score(valid["y"], valid["smooth"])
    print(f"Validation AUC of this feature alone -> "
          f"raw target-encoding: {auc_raw:.4f} | smoothed: {auc_smooth:.4f}")

    well = valid[valid["train_support"] >= min_support]
    thin = valid[(valid["train_support"] > 0) & (valid["train_support"] < min_support)]
    if len(well) > 50 and well["y"].nunique() > 1:
        print(f"  well-supported levels (>= {min_support} train rows, "
              f"{len(well)/len(valid):.0%} of valid): AUC = "
              f"{roc_auc_score(well['y'], well['smooth']):.4f}")
    if len(thin) > 50 and thin["y"].nunique() > 1:
        print(f"  thin levels (< {min_support} train rows, "
              f"{len(thin)/len(valid):.0%} of valid): AUC = "
              f"{roc_auc_score(thin['y'], thin['smooth']):.4f}")
    return auc_raw, auc_smooth


def main() -> None:
    for feature in ("ZIP_CD", "VEHICLE_MAKE_MODEL_mode"):
        train, valid = _build(feature)
        _coverage(feature, train, valid)
        _signal_survival(train, valid)


if __name__ == "__main__":
    main()
