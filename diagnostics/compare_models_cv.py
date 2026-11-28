"""Compare baseline model families with identical training-only CV folds."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.quote_conversion import SEED, _features

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "2026-travelers-umc-training" / "training"
VALIDATION_DIR = ROOT / "2026-travelers-umc-validation" / "validation"
HOLDOUT_DIR = ROOT / "2026-travelers-umc-holdout" / "holdout"
OUTPUT_PATH = ROOT / "outputs" / "model_cv_comparison.csv"
SUBMISSIONS_DIR = ROOT / "submissions"
FOLDS = 5
TARGET = "CONVERT_IND"
POLICY_ID = "POLICY_ID"


def _read_csv(name: str) -> pd.DataFrame:
    path = TRAIN_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Required training file was not found: {path}")
    return pd.read_csv(path, dtype={POLICY_ID: "string"})


def _preprocessor(
    numeric_columns: list[str], categorical_columns: list[str]
) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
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
                categorical_columns,
            ),
        ],
        remainder="drop",
    )


def _models(
    numeric_columns: list[str], categorical_columns: list[str]
) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("preprocessing", _preprocessor(numeric_columns, categorical_columns)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=300,
                        solver="liblinear",
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            [
                (
                    "preprocessing",
                    _preprocessor(numeric_columns, categorical_columns),
                ),
                (
                    "model",
                    lgb.LGBMClassifier(
                        objective="binary",
                        n_estimators=1000,
                        learning_rate=0.025,
                        num_leaves=15,
                        max_depth=-1,
                        min_child_samples=40,
                        subsample=0.85,
                        subsample_freq=1,
                        colsample_bytree=0.85,
                        reg_lambda=2.0,
                        random_state=SEED,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            [
                ("preprocessing", _preprocessor(numeric_columns, categorical_columns)),
                (
                    "model",
                    XGBClassifier(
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
                    ),
                ),
            ]
        ),
    }


def _top_decile_precision(
    labels: np.ndarray, probabilities: np.ndarray
) -> float:
    top_count = int(np.ceil(len(labels) * 0.10))
    top_indices = np.argsort(-probabilities, kind="stable")[:top_count]
    return float(labels[top_indices].mean())


def _generate_submissions(
    train_features: pd.DataFrame,
    train_labels: np.ndarray,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> None:
    validation_policy = pd.read_csv(
        VALIDATION_DIR / "policies_validate_features.csv",
        dtype={POLICY_ID: "string"},
    )
    validation_target = pd.read_csv(
        VALIDATION_DIR / "policies_validate_target.csv",
        dtype={POLICY_ID: "string"},
    )
    holdout_policy = pd.read_csv(
        HOLDOUT_DIR / "policies_holdout_features.csv",
        dtype={POLICY_ID: "string"},
    )
    validation_drivers = _read_csv_from(VALIDATION_DIR / "drivers_validate.csv")
    validation_vehicles = _read_csv_from(VALIDATION_DIR / "vehicles_validate.csv")
    holdout_drivers = _read_csv_from(HOLDOUT_DIR / "drivers_holdout.csv")
    holdout_vehicles = _read_csv_from(HOLDOUT_DIR / "vehicles_holdout.csv")

    validation_labels = validation_target.set_index(POLICY_ID)[TARGET].reindex(
        validation_policy[POLICY_ID]
    )
    validation_labels = pd.to_numeric(validation_labels, errors="coerce")
    if validation_labels.isna().any() or not validation_labels.isin([0, 1]).all():
        raise ValueError("Validation targets do not align with validation policy IDs.")

    validation_features = _features(
        validation_policy, validation_drivers, validation_vehicles
    )
    holdout_features = _features(holdout_policy, holdout_drivers, holdout_vehicles)
    validation_ids = validation_features[POLICY_ID].astype("string").reset_index(drop=True)
    if not validation_ids.equals(
        validation_policy[POLICY_ID].astype("string").reset_index(drop=True)
    ):
        raise ValueError("Validation feature order does not match validation policy IDs.")
    holdout_ids = holdout_features[POLICY_ID].astype("string").reset_index(drop=True)

    validation_features = validation_features.drop(columns=POLICY_ID)
    holdout_features = holdout_features.drop(columns=POLICY_ID)
    for frame in (validation_features, holdout_features):
        if frame.columns.tolist() != train_features.columns.tolist():
            raise ValueError("Training, validation, and holdout features do not align.")
        for column in categorical_columns:
            values = frame[column].astype(object)
            frame[column] = values.where(pd.notna(values), np.nan)

    combined_features = pd.concat(
        [train_features, validation_features], ignore_index=True
    )
    combined_labels = np.concatenate(
        [train_labels, validation_labels.to_numpy(dtype=int)]
    )
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    template = pd.read_csv(ROOT / "sample_submission.csv")

    for model_name in ("xgboost", "lightgbm"):
        model = _models(numeric_columns, categorical_columns)[model_name]
        model.fit(combined_features, combined_labels)
        probabilities = model.predict_proba(holdout_features)[:, 1]
        if not np.isfinite(probabilities).all():
            raise ValueError(f"{model_name} returned non-finite holdout probabilities.")
        if ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError(f"{model_name} returned probabilities outside [0, 1].")
        submission = pd.DataFrame(
            {POLICY_ID: holdout_ids, "CONVERT_IND_PRED": probabilities}
        )
        if submission.columns.tolist() != template.columns.tolist():
            raise ValueError("Generated submission columns do not match the template.")
        if submission[POLICY_ID].duplicated().any():
            raise ValueError("Generated submission contains duplicate policy IDs.")
        if len(submission) != len(holdout_policy):
            raise ValueError("Generated submission row count does not match holdout.")

        path = SUBMISSIONS_DIR / f"submission_{model_name}_shared_cv_features.csv"
        submission.to_csv(path, index=False, float_format="%.10f")
        print(
            f"Saved {len(submission):,} {model_name} predictions to {path}"
        )


def _read_csv_from(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required data file was not found: {path}")
    return pd.read_csv(path, dtype={POLICY_ID: "string"})


def main() -> None:
    policy = _read_csv("policies_train.csv")
    drivers = _read_csv("drivers_train.csv")
    vehicles = _read_csv("vehicles_train.csv")
    labels = pd.to_numeric(policy[TARGET], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("Training target must contain only nonmissing 0/1 values.")

    features = _features(policy, drivers, vehicles)
    if features[POLICY_ID].duplicated().any():
        raise ValueError("Engineered policy features contain duplicate policy IDs.")
    feature_ids = features[POLICY_ID].astype("string").reset_index(drop=True)
    policy_ids = policy[POLICY_ID].astype("string").reset_index(drop=True)
    if not feature_ids.equals(policy_ids):
        raise ValueError("Engineered feature order does not match training labels.")
    features = features.drop(columns=POLICY_ID)
    labels_array = labels.to_numpy(dtype=int)

    categorical_columns = features.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
    for column in categorical_columns:
        values = features[column].astype(object)
        features[column] = values.where(pd.notna(values), np.nan)
    numeric_columns = [
        column for column in features.columns if column not in categorical_columns
    ]
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    rows: list[dict[str, float | int | str]] = []

    for fold_number, (train_indices, valid_indices) in enumerate(
        folds.split(features, labels_array), start=1
    ):
        fold_train_x = features.iloc[train_indices]
        fold_valid_x = features.iloc[valid_indices]
        fold_train_y = labels_array[train_indices]
        fold_valid_y = labels_array[valid_indices]

        for model_name, model in _models(
            numeric_columns, categorical_columns
        ).items():
            model.fit(fold_train_x, fold_train_y)
            probabilities = model.predict_proba(fold_valid_x)[:, 1]
            rows.append(
                {
                    "model": model_name,
                    "fold": fold_number,
                    "roc_auc": float(roc_auc_score(fold_valid_y, probabilities)),
                    "precision_at_top_decile": _top_decile_precision(
                        fold_valid_y, probabilities
                    ),
                }
            )
            print(
                f"fold={fold_number} model={model_name} "
                f"auc={rows[-1]['roc_auc']:.5f} "
                f"top_decile_precision="
                f"{rows[-1]['precision_at_top_decile']:.5f}"
            )

    fold_results = pd.DataFrame(rows)
    summary = (
        fold_results.groupby("model", as_index=False)
        .agg(
            mean_roc_auc=("roc_auc", "mean"),
            std_roc_auc=("roc_auc", "std"),
            mean_precision_at_top_decile=("precision_at_top_decile", "mean"),
            std_precision_at_top_decile=("precision_at_top_decile", "std"),
            folds=("fold", "count"),
        )
        .sort_values(
            ["mean_roc_auc", "mean_precision_at_top_decile"],
            ascending=False,
            ignore_index=True,
        )
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_PATH, index=False)
    print("CV summary:")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
    print(f"Saved summary to {OUTPUT_PATH}")
    _generate_submissions(
        features,
        labels_array,
        numeric_columns,
        categorical_columns,
    )
    print(
        json.dumps(
            {
                "folds": FOLDS,
                "training_rows": len(features),
                "feature_count": len(features.columns),
                "feature_set": "shared quote_conversion policy/driver/vehicle features",
                "validation_labels_used": False,
                "holdout_data_used": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
