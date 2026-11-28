"""Feature diagnostics for the quote-conversion model.

Answers two questions before we prune the engineered feature set:
  1. How many drivers / vehicles does a policy actually have? (Decides whether
     the mean/min/max/std/nunique aggregates carry any information.)
  2. Which engineered features actually earn their place? (LightGBM gain/split
     importance, plus structural flags for constant / all-missing / redundant
     columns.)

Writes outputs/feature_diagnostics.csv and prints a summary. Reuses the exact
feature engineering from quote_conversion.py so the verdict matches the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.quote_conversion import (
    FILES,
    OUTPUT_DIR,
    SEED,
    _features,
    _gbm_model,
)


def _records_per_policy(related: pd.DataFrame, label: str) -> pd.DataFrame:
    counts = related.groupby("POLICY_ID").size()
    distribution = (
        counts.value_counts()
        .sort_index()
        .rename("policy_count")
        .reset_index()
        .rename(columns={"index": "records_per_policy"})
    )
    distribution.columns = ["records_per_policy", "policy_count"]
    total = int(distribution["policy_count"].sum())
    distribution["pct_of_policies"] = (distribution["policy_count"] / total * 100).round(2)
    multi = int(counts.gt(1).sum())
    print(f"\n=== {label}: records per policy ===")
    print(distribution.to_string(index=False))
    print(
        f"{label}: {multi:,} of {total:,} policies ({multi / total:.1%}) have >1 record; "
        f"max = {int(counts.max())}, mean = {counts.mean():.3f}"
    )
    if multi / total < 0.01:
        print(
            f"  -> VERDICT: <1% of policies are multi-{label.lower()}. "
            f"mean==min==max, std is NaN, nunique==1 for almost every row. "
            f"These aggregates are structurally dead."
        )
    return distribution


def _structural_flags(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in features.columns:
        series = features[column]
        nunique = int(series.nunique(dropna=True))
        pct_missing = float(series.isna().mean() * 100)
        rows.append(
            {
                "feature": column,
                "nunique": nunique,
                "pct_missing": round(pct_missing, 2),
                "is_constant": nunique <= 1,
                "is_all_missing": pct_missing >= 99.99,
                "is_std_feature": column.endswith("_std"),
                "is_nunique_feature": column.endswith("_nunique"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    train_policy = pd.read_csv(FILES["train_policy"])
    drivers = pd.read_csv(FILES["train_drivers"])
    vehicles = pd.read_csv(FILES["train_vehicles"])

    _records_per_policy(drivers, "Drivers")
    _records_per_policy(vehicles, "Vehicles")

    y = train_policy.set_index("POLICY_ID")["CONVERT_IND"].astype(int)
    features = _features(train_policy, drivers, vehicles)
    y = y.reindex(features["POLICY_ID"]).reset_index(drop=True)
    features = features.drop(columns="POLICY_ID")
    print(f"\nEngineered feature count: {features.shape[1]}")

    # LightGBM wants explicit category dtype for the string columns.
    categorical = features.select_dtypes(include=["object", "string"]).columns.tolist()
    model_frame = features.copy()
    for column in categorical:
        model_frame[column] = model_frame[column].astype("category")

    train_idx, valid_idx = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y
    )
    model = _gbm_model()
    model.fit(
        model_frame.iloc[train_idx],
        y.iloc[train_idx],
        eval_set=[(model_frame.iloc[valid_idx], y.iloc[valid_idx])],
        categorical_feature=categorical,
    )

    importance = pd.DataFrame(
        {
            "feature": model_frame.columns,
            "gain_importance": model.booster_.feature_importance(importance_type="gain"),
            "split_importance": model.booster_.feature_importance(importance_type="split"),
        }
    )
    importance["gain_pct"] = (
        importance["gain_importance"] / importance["gain_importance"].sum() * 100
    ).round(3)

    report = (
        importance.merge(_structural_flags(features), on="feature", how="left")
        .sort_values("gain_importance", ascending=False)
        .reset_index(drop=True)
    )
    report["cumulative_gain_pct"] = report["gain_pct"].cumsum().round(2)
    report["recommend_drop"] = (
        report["is_constant"]
        | report["is_all_missing"]
        | ((report["gain_importance"] == 0) & (report["is_std_feature"] | report["is_nunique_feature"]))
    )

    out_path = OUTPUT_DIR / "feature_diagnostics.csv"
    report.to_csv(out_path, index=False)

    print("\n=== Top 20 features by gain importance ===")
    print(
        report.head(20)[["feature", "gain_pct", "cumulative_gain_pct", "pct_missing"]]
        .to_string(index=False)
    )

    zero_gain = int((report["gain_importance"] == 0).sum())
    top10_cum = float(report.head(10)["gain_pct"].sum())
    n_for_90 = int((report["cumulative_gain_pct"] <= 90).sum()) + 1
    print("\n=== Summary ===")
    print(f"Total engineered features : {len(report)}")
    print(f"Zero-gain (never split on): {zero_gain}")
    print(f"Constant columns          : {int(report['is_constant'].sum())}")
    print(f"All-missing columns       : {int(report['is_all_missing'].sum())}")
    print(f"std / nunique columns     : {int(report['is_std_feature'].sum() + report['is_nunique_feature'].sum())}")
    print(f"Flagged recommend_drop    : {int(report['recommend_drop'].sum())}")
    print(f"Top 10 features carry      : {top10_cum:.1f}% of total gain")
    print(f"Features to reach 90% gain : {n_for_90}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
