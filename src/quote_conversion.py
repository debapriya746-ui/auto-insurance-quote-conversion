"""Core data pipeline for quote-conversion modeling (imported by almost every script).

Provides:
  FILES / ROOT / OUTPUT_DIR   paths to the raw competition tables and output folders
  _aggregate_related()        roll a one-to-many table (drivers or vehicles) up to one
                              row per policy: numeric mean/min/max/std, categorical
                              mode + number of distinct levels, and a record count
  _features()                 policy columns + quote-date parts + driver and vehicle
                              roll-ups -> one modeling row per POLICY_ID
  baseline models             one-hot logistic regression and LightGBM, plus metrics
                              (ROC AUC, Brier score, top-decile precision)

Run directly (python -m src.quote_conversion) to train both baselines on the training
split, evaluate them on validation, refit the better one on train + validation, and write holdout
predictions to submissions/submission_baseline.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
SUBMISSIONS_DIR = ROOT / "submissions"  # git-ignored; created on first import
SUBMISSIONS_DIR.mkdir(exist_ok=True)
SEED = 2026

FILES = {
    "train_policy": ROOT / "2026-travelers-umc-training" / "training" / "policies_train.csv",
    "train_drivers": ROOT / "2026-travelers-umc-training" / "training" / "drivers_train.csv",
    "train_vehicles": ROOT / "2026-travelers-umc-training" / "training" / "vehicles_train.csv",
    "valid_features": ROOT / "2026-travelers-umc-validation" / "validation" / "policies_validate_features.csv",
    "valid_target": ROOT / "2026-travelers-umc-validation" / "validation" / "policies_validate_target.csv",
    "valid_drivers": ROOT / "2026-travelers-umc-validation" / "validation" / "drivers_validate.csv",
    "valid_vehicles": ROOT / "2026-travelers-umc-validation" / "validation" / "vehicles_validate.csv",
    "holdout_features": ROOT / "2026-travelers-umc-holdout" / "holdout" / "policies_holdout_features.csv",
    "holdout_drivers": ROOT / "2026-travelers-umc-holdout" / "holdout" / "drivers_holdout.csv",
    "holdout_vehicles": ROOT / "2026-travelers-umc-holdout" / "holdout" / "vehicles_holdout.csv",
}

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
VEHICLE_CATEGORICAL = [
    "OWNERSHIP_TYPE",
    "COLOR",
    # MAKE_MODEL dropped: ~1,000 levels, 33% of model gain but validation AUC
    # ~0.48 (below random) -- pure memorization that hurt generalization.
]
POLICY_CATEGORICAL = [
    "DISCOUNT_IND",
    "HOME_POLICY_IND",
    "STATE_CD",
    "PRIOR_CARRIER_GRP",
    "COV_PKG_TYPE",
    "PRIMARY_PARKING",
    "QUOTE_CHANNEL",
]
EXCLUDED_POLICY_COLUMNS = {
    "POLICY_ID",
    "CONVERT_IND",
    "CALL_NOTE",
    "SPLIT_FLAG",
    "QUOTE_DT",
    # ZIP_CD dropped: ~1,168 levels, 44% of model gain but validation AUC ~0.53
    # (well-supported levels ~0.50). STATE_CD and CAT_ZONE carry usable geography.
    "ZIP_CD",
}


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
    grouped = related.groupby("POLICY_ID", sort=False)
    numeric = grouped[numeric_columns].agg(["mean", "min", "max", "std"])
    numeric.columns = [f"{prefix}_{column}_{stat}" for column, stat in numeric.columns]
    categorical = grouped[categorical_columns].agg(
        {**{column: _mode for column in categorical_columns}}
    )
    categorical.columns = [f"{prefix}_{column}_mode" for column in categorical.columns]
    diversity = grouped[categorical_columns].nunique().add_prefix(f"{prefix}_")
    diversity.columns = [f"{column}_nunique" for column in diversity.columns]
    result = numeric.join(categorical).join(diversity)
    result[f"{prefix}_record_count"] = grouped.size()
    return (
        pd.DataFrame({"POLICY_ID": policy_ids})
        .merge(result, left_on="POLICY_ID", right_index=True, how="left", validate="one_to_one")
        .drop(columns="POLICY_ID")
        .reset_index(drop=True)
    )


def _features(
    policy: pd.DataFrame, drivers: pd.DataFrame, vehicles: pd.DataFrame
) -> pd.DataFrame:
    base = policy.copy()
    quote_date = pd.to_datetime(base.pop("QUOTE_DT"), errors="raise")
    base["QUOTE_YEAR"] = quote_date.dt.year
    base["QUOTE_MONTH"] = quote_date.dt.month
    base["QUOTE_DAY_OF_WEEK"] = quote_date.dt.dayofweek
    base = base.drop(columns=[column for column in EXCLUDED_POLICY_COLUMNS if column in base])
    base.insert(0, "POLICY_ID", policy["POLICY_ID"].to_numpy())

    driver_features = _aggregate_related(
        policy["POLICY_ID"],
        drivers,
        "DRIVER",
        DRIVER_NUMERIC,
        DRIVER_CATEGORICAL,
    )
    vehicle_features = _aggregate_related(
        policy["POLICY_ID"],
        vehicles,
        "VEHICLE",
        VEHICLE_NUMERIC,
        VEHICLE_CATEGORICAL,
    )
    features = pd.concat(
        [
            base.reset_index(drop=True),
            driver_features,
            vehicle_features,
        ],
        axis=1,
    )
    if features.columns.duplicated().any():
        duplicates = features.columns[features.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate engineered feature columns: {duplicates}")
    return features


def _prepare_categories(
    train: pd.DataFrame, valid: pd.DataFrame, holdout: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    train = train.copy()
    valid = valid.copy()
    holdout = holdout.copy()
    categorical_columns = train.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric_columns = train.columns.difference(categorical_columns).tolist()
    for column in categorical_columns:
        categories = pd.Index(
            pd.concat(
                [
                    train[column].astype("string"),
                    valid[column].astype("string"),
                    holdout[column].astype("string"),
                ],
                ignore_index=True,
            )
            .dropna()
            .unique()
        )
        for frame in (train, valid, holdout):
            frame[column] = pd.Categorical(
                frame[column].astype("string"), categories=categories
            )
    return train, valid, holdout, numeric_columns, categorical_columns


def _logistic_model(numeric_columns: list[str], categorical_columns: list[str]) -> Pipeline:
    preprocessing = ColumnTransformer(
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
                OneHotEncoder(handle_unknown="ignore", min_frequency=10),
                categorical_columns,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            (
                "model",
                LogisticRegression(
                    max_iter=300,
                    solver="liblinear",
                    random_state=SEED,
                ),
            ),
        ]
    )


def _logistic_input(frame: pd.DataFrame, categorical_columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in categorical_columns:
        values = result[column].astype(object)
        result[column] = values.where(pd.notna(values), "__MISSING__").astype(str)
    return result


def _gbm_model(n_estimators: int = 1000) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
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
    )


def _metrics(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    top_count = int(np.ceil(len(y_true) * 0.10))
    top_indices = np.argsort(-probabilities, kind="stable")[:top_count]
    prevalence = float(y_true.mean())
    top_precision = float(y_true.iloc[top_indices].mean())
    return {
        "auc_roc": float(roc_auc_score(y_true, probabilities)),
        "precision_at_top_decile": top_precision,
        "top_decile_lift": top_precision / prevalence,
        "base_conversion_rate": prevalence,
        "brier_score": float(brier_score_loss(y_true, probabilities)),
    }


def _save_evaluation(
    y_true: pd.Series,
    probabilities: np.ndarray,
    model_name: str,
    metrics: dict[str, float],
    model: object,
    feature_names: list[str],
) -> None:
    rank = pd.Series(probabilities).rank(method="first", ascending=False).to_numpy()
    deciles = np.floor((rank - 1) * 10 / len(rank)).astype(int) + 1
    detail = pd.DataFrame(
        {
            "POLICY_ID": y_true.index,
            "CONVERT_IND": y_true.to_numpy(),
            "PREDICTED_PROBABILITY": probabilities,
            "DECILE": deciles,
        }
    )
    summary = (
        detail.groupby("DECILE", as_index=False)
        .agg(
            quote_count=("CONVERT_IND", "size"),
            observed_conversion_rate=("CONVERT_IND", "mean"),
            mean_predicted_probability=("PREDICTED_PROBABILITY", "mean"),
        )
        .sort_values("DECILE")
    )
    summary["cumulative_conversion_rate"] = (
        detail.sort_values("PREDICTED_PROBABILITY", ascending=False)
        .groupby("DECILE")["CONVERT_IND"]
        .sum()
        .sort_index()
        .cumsum()
        .to_numpy()
        / summary["quote_count"].cumsum().to_numpy()
    )
    summary.to_csv(OUTPUT_DIR / "validation_deciles.csv", index=False)

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(fpr, tpr, label=f"AUC = {metrics['auc_roc']:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[0].legend(loc="lower right")
    axes[1].plot(
        summary["DECILE"],
        summary["observed_conversion_rate"],
        marker="o",
        label="Observed",
    )
    axes[1].plot(
        summary["DECILE"],
        summary["mean_predicted_probability"],
        marker="o",
        label="Predicted",
    )
    axes[1].set(
        xlabel="Score decile (1 = highest)",
        ylabel="Conversion rate",
        title="Calibration by score decile",
        xticks=range(1, 11),
    )
    axes[1].legend()
    axes[2].bar(summary["DECILE"], summary["observed_conversion_rate"])
    axes[2].axhline(
        metrics["base_conversion_rate"],
        linestyle="--",
        color="red",
        label="Overall rate",
    )
    axes[2].set(
        xlabel="Score decile (1 = highest)",
        ylabel="Observed conversion rate",
        title="Decile lift",
        xticks=range(1, 11),
    )
    axes[2].legend()
    fig.suptitle(f"Validation results: {model_name}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "validation_diagnostics.png", dpi=180)
    plt.close(fig)

    if isinstance(model, lgb.LGBMClassifier):
        importance = pd.DataFrame(
            {
                "feature": feature_names,
                "gain_importance": model.booster_.feature_importance(importance_type="gain"),
                "split_importance": model.booster_.feature_importance(importance_type="split"),
            }
        ).sort_values("gain_importance", ascending=False)
        importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = {name: pd.read_csv(path) for name, path in FILES.items()}

    train_policy = data["train_policy"]
    y_train = train_policy.set_index("POLICY_ID")["CONVERT_IND"].astype(int)
    train_features = _features(train_policy, data["train_drivers"], data["train_vehicles"])

    valid_policy = data["valid_features"]
    valid_target = data["valid_target"].set_index("POLICY_ID")["CONVERT_IND"].astype(int)
    valid_target = valid_target.reindex(valid_policy["POLICY_ID"])
    if valid_target.isna().any():
        raise ValueError("Validation targets do not align with validation feature IDs.")
    valid_target.index = valid_policy["POLICY_ID"].to_numpy()
    valid_features = _features(valid_policy, data["valid_drivers"], data["valid_vehicles"])

    holdout_policy = data["holdout_features"]
    holdout_features = _features(
        holdout_policy, data["holdout_drivers"], data["holdout_vehicles"]
    )
    holdout_ids = holdout_policy["POLICY_ID"].reset_index(drop=True)

    y_train = y_train.reindex(train_policy["POLICY_ID"])
    y_train.index = train_policy["POLICY_ID"].to_numpy()
    train_features = train_features.drop(columns="POLICY_ID")
    valid_features = valid_features.drop(columns="POLICY_ID")
    holdout_features = holdout_features.drop(columns="POLICY_ID")
    train_features, valid_features, holdout_features, numeric, categorical = (
        _prepare_categories(train_features, valid_features, holdout_features)
    )

    train_indices, internal_indices = train_test_split(
        np.arange(len(y_train)),
        test_size=0.2,
        random_state=SEED,
        stratify=y_train.to_numpy(),
    )
    internal_train_x = train_features.iloc[train_indices]
    internal_valid_x = train_features.iloc[internal_indices]
    internal_train_y = y_train.iloc[train_indices]
    internal_valid_y = y_train.iloc[internal_indices]

    logistic = _logistic_model(numeric, categorical)
    logistic.fit(_logistic_input(internal_train_x, categorical), internal_train_y)
    logistic_internal_probability = logistic.predict_proba(
        _logistic_input(internal_valid_x, categorical)
    )[:, 1]
    logistic_internal_metrics = _metrics(internal_valid_y, logistic_internal_probability)

    internal_gbm = _gbm_model()
    internal_gbm.fit(
        internal_train_x,
        internal_train_y,
        eval_set=[(internal_valid_x, internal_valid_y)],
        callbacks=[lgb.early_stopping(75, verbose=False)],
    )
    gbm_internal_probability = internal_gbm.predict_proba(
        internal_valid_x, num_iteration=internal_gbm.best_iteration_
    )[:, 1]
    gbm_internal_metrics = _metrics(internal_valid_y, gbm_internal_probability)

    candidates = {
        "logistic_regression": (logistic_internal_metrics, "logistic"),
        "lightgbm": (gbm_internal_metrics, "lightgbm"),
    }
    selected_name = max(
        candidates,
        key=lambda name: (
            candidates[name][0]["auc_roc"],
            candidates[name][0]["precision_at_top_decile"],
        ),
    )
    selected_model_type = candidates[selected_name][1]

    if selected_model_type == "lightgbm":
        evaluation_model = _gbm_model(
            n_estimators=max(1, int(internal_gbm.best_iteration_ or 1))
        )
        evaluation_model.fit(train_features, y_train)
        validation_probability = evaluation_model.predict_proba(valid_features)[:, 1]
        final_model = _gbm_model(
            n_estimators=max(1, int(internal_gbm.best_iteration_ or 1))
        )
    else:
        evaluation_model = _logistic_model(numeric, categorical)
        evaluation_model.fit(_logistic_input(train_features, categorical), y_train)
        validation_probability = evaluation_model.predict_proba(
            _logistic_input(valid_features, categorical)
        )[:, 1]
        final_model = _logistic_model(numeric, categorical)

    validation_metrics = _metrics(valid_target, validation_probability)
    _save_evaluation(
        valid_target,
        validation_probability,
        selected_name,
        validation_metrics,
        evaluation_model,
        train_features.columns.tolist(),
    )

    combined_features = pd.concat([train_features, valid_features], ignore_index=True)
    combined_target = pd.concat(
        [y_train.reset_index(drop=True), valid_target.reset_index(drop=True)],
        ignore_index=True,
    )
    if selected_model_type == "logistic":
        final_model.fit(
            _logistic_input(combined_features, categorical), combined_target
        )
        holdout_probability = final_model.predict_proba(
            _logistic_input(holdout_features, categorical)
        )[:, 1]
    else:
        final_model.fit(combined_features, combined_target)
        holdout_probability = final_model.predict_proba(holdout_features)[:, 1]
    submission = pd.DataFrame(
        {
            "POLICY_ID": holdout_ids,
            "CONVERT_IND_PRED": holdout_probability,
        }
    )
    template = pd.read_csv(ROOT / "sample_submission.csv")
    if submission.columns.tolist() != template.columns.tolist():
        raise ValueError("Generated submission columns do not match sample_submission.csv.")
    submission.to_csv(SUBMISSIONS_DIR / "submission_baseline.csv", index=False)

    report = {
        "selected_model": selected_name,
        "selection_split": {
            "method": "stratified 80/20 split of labeled training data",
            "seed": SEED,
            "logistic_regression": logistic_internal_metrics,
            "lightgbm": gbm_internal_metrics,
            "lightgbm_best_iteration": int(internal_gbm.best_iteration_ or 0),
        },
        "validation": validation_metrics,
        "training_rows": int(len(train_features)),
        "validation_rows": int(len(valid_features)),
        "holdout_rows": int(len(holdout_features)),
        "holdout_positive_rate": None,
        "excluded_fields": sorted(EXCLUDED_POLICY_COLUMNS - {"QUOTE_DT"}),
        "notes": [
            "CALL_NOTE is excluded because it is absent from validation/holdout and may contain post-quote information.",
            "POLICY_ID and SPLIT_FLAG are excluded as identifiers/partition metadata.",
            "Validation labels are used only for reported evaluation; the final submission model is refit on training plus validation labels.",
        ],
    }
    (OUTPUT_DIR / "model_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print(json.dumps(report, indent=2))
    print(f"Saved {len(submission)} holdout predictions to {SUBMISSIONS_DIR / 'submission_baseline.csv'}")


if __name__ == "__main__":
    main()
