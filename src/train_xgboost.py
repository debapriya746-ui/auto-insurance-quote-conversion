"""Shared XGBoost feature pipeline (imported by most experiments as `xgb`).

Builds one modeling row per policy from the three raw tables:
  - policy columns + quote-date parts
  - driver and vehicle roll-ups (mean/min/max/std, mode, distinct-level counts)
  - primary-vehicle features: the CAR_NO == 1 vehicle's attributes, including MAKE
    parsed from MAKE_MODEL, kept as explicit columns instead of being averaged away
  - a driver-count x listed-vehicle-count interaction group (1-2/3/4+ drivers by
    1-2/3-4/5+ vehicles), counting the vehicle rows actually listed

Run directly (python -m src.train_xgboost) to fit a one-hot XGBoost on the training
split, report a stratified 80/20 internal evaluation, and score the holdout.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

LOGGER = logging.getLogger("train_xgboost")
ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "2026-travelers-umc-training" / "training"
HOLDOUT_DIR = ROOT / "2026-travelers-umc-holdout" / "holdout"
SUBMISSIONS_DIR = ROOT / "submissions"
EXPERIMENT_NAME = "xgboost_primary_vehicle_driver_vehicle_interaction_v1"
OUTPUT_PATH = SUBMISSIONS_DIR / f"submission_{EXPERIMENT_NAME}.csv"
SEED = 2026
TARGET = "CONVERT_IND"
POLICY_ID = "POLICY_ID"

DRIVER_NUMERIC = [
    "DRIVER_AGE",
    "SAFETY_RATING",
    "HIGH_EDU_IND",
    "COMMUTE_MILES_DAILY",
    "TELEMATICS_OPT_IN",
    "ACCIDENT_FREE_YRS",
    "SAFETY_SCORE_ADJ",
    "DRIVER_AGE_MONTHS",
]
DRIVER_CATEGORICAL = ["GENDER", "LIVING_STATUS", "MARITAL_STATUS"]
VEHICLE_NUMERIC = [
    "VEHICLE_AGE",
    "ANNUAL_MILEAGE",
    "ANTI_THEFT_IND",
    "SAFETY_FEATURE_SCORE",
    "GARAGE_IND",
    "VEHICLE_AGE_MONTHS",
    "DEPRECIATION_FACTOR",
]
VEHICLE_CATEGORICAL = ["OWNERSHIP_TYPE", "COLOR", "MAKE"]
EXCLUDED_POLICY_COLUMNS = {
    POLICY_ID,
    TARGET,
    "QUOTE_DT",
    "CALL_NOTE",
    "SPLIT_FLAG",
    "CREDIT_SCORE_SCALED",
    "MONTHLY_PREMIUM",
}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file was not found: {path}")
    return pd.read_csv(path, dtype={POLICY_ID: "string"})


def _mode(values: pd.Series) -> object:
    modes = values.dropna().mode()
    return modes.iloc[0] if not modes.empty else np.nan


def _aggregate_related(
    policy_ids: pd.Series,
    related: pd.DataFrame,
    prefix: str,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> pd.DataFrame:
    if related[POLICY_ID].isna().any():
        raise ValueError(f"{prefix} data contains missing policy IDs.")
    unexpected_ids = set(related[POLICY_ID]) - set(policy_ids)
    if unexpected_ids:
        raise ValueError(
            f"{prefix} data contains {len(unexpected_ids)} policy IDs "
            "not present in its policy table."
        )

    grouped = related.groupby(POLICY_ID, sort=False)
    numeric = grouped[numeric_columns].agg(["mean", "min", "max", "std"])
    numeric.columns = [
        f"{prefix}_{column}_{stat}" for column, stat in numeric.columns
    ]
    categorical = grouped[categorical_columns].agg(
        {column: _mode for column in categorical_columns}
    )
    categorical.columns = [
        f"{prefix}_{column}_mode" for column in categorical.columns
    ]
    diversity = grouped[categorical_columns].nunique()
    diversity.columns = [
        f"{prefix}_{column}_nunique" for column in diversity.columns
    ]
    aggregate = numeric.join(categorical).join(diversity)
    aggregate[f"{prefix}_record_count"] = grouped.size()

    policy_frame = pd.DataFrame({POLICY_ID: policy_ids})
    if policy_frame[POLICY_ID].duplicated().any():
        raise ValueError("Policy data must contain one row per POLICY_ID.")
    result = policy_frame.merge(
        aggregate,
        left_on=POLICY_ID,
        right_index=True,
        how="left",
        validate="one_to_one",
        sort=False,
    )
    return result.drop(columns=POLICY_ID).reset_index(drop=True)


def _policy_features(policy: pd.DataFrame) -> pd.DataFrame:
    if policy[POLICY_ID].isna().any() or policy[POLICY_ID].duplicated().any():
        raise ValueError("Policy IDs must be present and unique.")
    quote_date = pd.to_datetime(policy["QUOTE_DT"], errors="raise")
    base = policy.copy()
    base["QUOTE_YEAR"] = quote_date.dt.year
    base["QUOTE_MONTH"] = quote_date.dt.month
    base["QUOTE_DAY_OF_WEEK"] = quote_date.dt.dayofweek

    zip_code = pd.to_numeric(base["ZIP_CD"], errors="coerce").astype("Int64")
    base["ZIP_CD"] = zip_code.astype("string").fillna("__MISSING__").astype(object)
    return base.drop(
        columns=[column for column in EXCLUDED_POLICY_COLUMNS if column in base]
    ).reset_index(drop=True)


def _primary_vehicle_features(
    policy_ids: pd.Series,
    vehicles: pd.DataFrame,
) -> pd.DataFrame:
    """Extract CAR_NO=1 attributes as explicit policy-level features."""
    primary = vehicles.loc[vehicles["CAR_NO"].eq(1)].copy()
    if primary[POLICY_ID].duplicated().any():
        raise ValueError("More than one primary vehicle exists for a policy.")
    if set(primary[POLICY_ID]) != set(policy_ids):
        raise ValueError("Each policy must have exactly one CAR_NO=1 vehicle.")

    primary["MAKE"] = (
        primary["MAKE_MODEL"]
        .fillna("")
        .astype(str)
        .str.split(":", n=1)
        .str[0]
        .str.strip()
        .replace("", np.nan)
    )
    columns = {
        "VEHICLE_AGE": "PRIMARY_VEHICLE_AGE",
        "ANNUAL_MILEAGE": "PRIMARY_VEHICLE_ANNUAL_MILEAGE",
        "ANTI_THEFT_IND": "PRIMARY_VEHICLE_ANTI_THEFT_IND",
        "SAFETY_FEATURE_SCORE": "PRIMARY_VEHICLE_SAFETY_FEATURE_SCORE",
        "GARAGE_IND": "PRIMARY_VEHICLE_GARAGE_IND",
        "VEHICLE_AGE_MONTHS": "PRIMARY_VEHICLE_AGE_MONTHS",
        "DEPRECIATION_FACTOR": "PRIMARY_VEHICLE_DEPRECIATION_FACTOR",
        "OWNERSHIP_TYPE": "PRIMARY_VEHICLE_OWNERSHIP_TYPE",
        "COLOR": "PRIMARY_VEHICLE_COLOR",
        "MAKE": "PRIMARY_VEHICLE_MAKE",
    }
    primary = primary.set_index(POLICY_ID).reindex(policy_ids)
    features = primary[list(columns)].rename(columns=columns)
    features.index = pd.RangeIndex(len(features))
    return features.reset_index(drop=True)


def _driver_vehicle_interaction_features(
    policy_ids: pd.Series,
    policy: pd.DataFrame,
    vehicles: pd.DataFrame,
) -> pd.DataFrame:
    """Create a policy-level interaction from driver and linked-car count groups."""
    if policy_ids.isna().any() or policy_ids.duplicated().any():
        raise ValueError("Policy IDs must be present and unique.")
    if vehicles[POLICY_ID].isna().any():
        raise ValueError("Vehicle data contains missing policy IDs.")
    unexpected_ids = set(vehicles[POLICY_ID]) - set(policy_ids)
    if unexpected_ids:
        raise ValueError(
            f"Vehicle data contains {len(unexpected_ids)} policy IDs "
            "not present in its policy table."
        )

    actual_vehicle_count = vehicles.groupby(POLICY_ID).size()
    policy_rows = policy.set_index(POLICY_ID).reindex(policy_ids)
    linked_count = actual_vehicle_count.reindex(policy_ids)
    if policy_rows["NUM_DRIVERS"].isna().any() or linked_count.isna().any():
        raise ValueError("Cannot create driver-vehicle groups for all policies.")

    driver_group = pd.cut(
        policy_rows["NUM_DRIVERS"].to_numpy(),
        bins=[0, 2, 3, np.inf],
        labels=["1-2", "3", "4+"],
    )
    vehicle_group = pd.cut(
        linked_count.to_numpy(),
        bins=[0, 2, 4, np.inf],
        labels=["1-2", "3-4", "5+"],
    )
    if pd.isna(driver_group).any() or pd.isna(vehicle_group).any():
        raise ValueError("Driver or linked vehicle counts are outside expected groups.")

    interaction = pd.Series(
        [
            f"{drivers} drivers x {cars} linked vehicles"
            for drivers, cars in zip(driver_group.astype(str), vehicle_group.astype(str))
        ],
        name="DRIVER_X_LINKED_VEHICLE_GROUP",
    )
    return interaction.to_frame()


def _build_features(
    policy: pd.DataFrame,
    drivers: pd.DataFrame,
    vehicles: pd.DataFrame,
) -> pd.DataFrame:
    vehicle_rows = vehicles.copy()
    vehicle_rows["MAKE"] = (
        vehicle_rows["MAKE_MODEL"]
        .fillna("")
        .astype(str)
        .str.split(":", n=1)
        .str[0]
        .str.strip()
        .replace("", np.nan)
    )

    driver_features = _aggregate_related(
        policy[POLICY_ID],
        drivers,
        "DRIVER",
        DRIVER_NUMERIC,
        DRIVER_CATEGORICAL,
    )
    vehicle_features = _aggregate_related(
        policy[POLICY_ID],
        vehicle_rows,
        "VEHICLE",
        VEHICLE_NUMERIC,
        VEHICLE_CATEGORICAL,
    )
    primary_vehicle_features = _primary_vehicle_features(
        policy[POLICY_ID],
        vehicle_rows,
    )
    interaction_features = _driver_vehicle_interaction_features(
        policy[POLICY_ID],
        policy,
        vehicles,
    )
    features = pd.concat(
        [
            _policy_features(policy),
            driver_features,
            vehicle_features,
            primary_vehicle_features,
            interaction_features,
        ],
        axis=1,
    )
    if features.columns.duplicated().any():
        raise ValueError("Feature construction produced duplicate column names.")
    if features.isna().all(axis=1).any():
        raise ValueError("At least one policy has no usable feature values.")
    return features


def _make_model(features: pd.DataFrame) -> Pipeline:
    categorical = features.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
    numeric = [column for column in features.columns if column not in categorical]

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                SimpleImputer(strategy="median"),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="__MISSING__",
                            ),
                        ),
                        (
                            "one_hot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=10,
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )

    classifier = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=600,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist",
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("xgboost", classifier),
        ]
    )


def _print_internal_evaluation(
    model: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_eval: pd.DataFrame,
    y_eval: pd.Series,
) -> None:
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_eval)[:, 1]
    print("Internal split (training data only):")
    print(f"  ROC-AUC:  {roc_auc_score(y_eval, probabilities):.4f}")
    print(f"  PR-AUC:   {average_precision_score(y_eval, probabilities):.4f}")
    print(f"  Log loss: {log_loss(y_eval, probabilities):.4f}")
    print(f"  Brier:    {brier_score_loss(y_eval, probabilities):.4f}")


def main() -> int:
    print(f"Experiment: {EXPERIMENT_NAME}")
    print(
        "Added feature group: driver-count group x linked vehicle-row-count group "
        "(1-2/3/4+ drivers by 1-2/3-4/5+ vehicles)."
    )
    train_policy = _read_csv(TRAIN_DIR / "policies_train.csv")
    train_drivers = _read_csv(TRAIN_DIR / "drivers_train.csv")
    train_vehicles = _read_csv(TRAIN_DIR / "vehicles_train.csv")

    holdout_policy = _read_csv(HOLDOUT_DIR / "policies_holdout_features.csv")
    holdout_drivers = _read_csv(HOLDOUT_DIR / "drivers_holdout.csv")
    holdout_vehicles = _read_csv(HOLDOUT_DIR / "vehicles_holdout.csv")

    y = pd.to_numeric(train_policy[TARGET], errors="coerce")
    if y.isna().any() or not y.isin([0, 1]).all():
        raise ValueError("Training target must contain only nonmissing 0/1 values.")
    y = y.astype(int).reset_index(drop=True)

    x_train_all = _build_features(
        train_policy,
        train_drivers,
        train_vehicles,
    )
    x_holdout = _build_features(
        holdout_policy,
        holdout_drivers,
        holdout_vehicles,
    )
    if x_train_all.columns.tolist() != x_holdout.columns.tolist():
        raise ValueError("Training and holdout feature columns do not align.")

    train_indices, eval_indices = train_test_split(
        np.arange(len(y)),
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )
    _print_internal_evaluation(
        _make_model(x_train_all),
        x_train_all.iloc[train_indices],
        y.iloc[train_indices],
        x_train_all.iloc[eval_indices],
        y.iloc[eval_indices],
    )

    final_model = _make_model(x_train_all)
    final_model.fit(x_train_all, y)
    probabilities = final_model.predict_proba(x_holdout)[:, 1]
    if not np.isfinite(probabilities).all():
        raise ValueError("Model returned non-finite holdout probabilities.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Model probabilities must be between 0 and 1.")

    submission = pd.DataFrame(
        {
            POLICY_ID: holdout_policy[POLICY_ID].reset_index(drop=True),
            "CONVERT_IND_PRED": probabilities,
        }
    )
    if submission[POLICY_ID].duplicated().any():
        raise ValueError("Submission contains duplicate policy IDs.")
    if len(submission) != len(holdout_policy):
        raise ValueError("Submission row count does not match holdout policies.")

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    submission.to_csv(OUTPUT_PATH, index=False, float_format="%.10f")
    print(f"Saved {len(submission):,} predictions to {OUTPUT_PATH}")
    print(
        "Predicted probability summary: "
        f"min={probabilities.min():.4f}, "
        f"mean={probabilities.mean():.4f}, "
        f"max={probabilities.max():.4f}"
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
