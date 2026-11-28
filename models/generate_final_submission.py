"""Early-phase submission: tuned XGBoost + frequency-encoded ZIP.

Best validation config from option1 (CV-tuned params) + option2 (frequency
encoding of ZIP_CD): validation AUC 0.6846 vs 0.6767 baseline. The final model
is refit on TRAIN + VALIDATION labels (all available labeled data, matching
quote_conversion.py's final-fit policy) and scores the holdout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.option2_encoding_xgboost import TUNED, _build_pipeline
from src import quote_conversion as qc
from src import train_xgboost as xgb

ROOT = qc.ROOT
OUT = ROOT / "submissions" / "submission_xgboost_tuned_freqenc.csv"
HIGH_CARD_THRESHOLD = 20


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def main():
    # --- training labels ---
    tr_pol = _read("train_policy")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))

    # --- validation labels (added to the final fit) ---
    va_pol = _read("valid_features")
    va_tgt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = va_tgt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))

    # --- holdout (to score) ---
    ho_pol = _read("holdout_features")
    holdout = xgb._build_features(ho_pol, _read("holdout_drivers"), _read("holdout_vehicles"))

    for name, frame in (("validation", valid), ("holdout", holdout)):
        if frame.columns.tolist() != train.columns.tolist():
            raise ValueError(f"{name} feature columns do not align with training.")

    x_all = pd.concat([train, valid], ignore_index=True)
    y_all = pd.concat([y_tr, y_va], ignore_index=True)
    print(f"Final fit rows: {len(x_all):,} (train {len(train):,} + valid {len(valid):,})")

    categorical = x_all.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [c for c in x_all.columns if c not in categorical]
    card = {c: x_all[c].nunique() for c in categorical}
    high_card = [c for c in categorical if card[c] > HIGH_CARD_THRESHOLD]
    low_card = [c for c in categorical if card[c] <= HIGH_CARD_THRESHOLD]
    print(f"Frequency-encoded (high-card): {high_card}")

    model = _build_pipeline(x_all, high_card, low_card, numeric, "frequency", TUNED)
    model.fit(x_all, y_all)
    proba = model.predict_proba(holdout)[:, 1]

    if not np.isfinite(proba).all() or ((proba < 0) | (proba > 1)).any():
        raise ValueError("Holdout probabilities are invalid.")

    submission = pd.DataFrame(
        {"POLICY_ID": ho_pol["POLICY_ID"].reset_index(drop=True),
         "CONVERT_IND_PRED": proba}
    )
    template = pd.read_csv(ROOT / "sample_submission.csv")
    if submission.columns.tolist() != template.columns.tolist():
        raise ValueError("Submission columns do not match sample_submission.csv.")
    if submission["POLICY_ID"].duplicated().any():
        raise ValueError("Duplicate POLICY_IDs in submission.")
    if len(submission) != len(ho_pol):
        raise ValueError("Submission row count does not match holdout.")

    submission.to_csv(OUT, index=False, float_format="%.10f")
    print(f"\nSaved {len(submission):,} predictions to {OUT}")
    print(f"Probability summary: min={proba.min():.4f}, "
          f"mean={proba.mean():.4f}, max={proba.max():.4f}")


if __name__ == "__main__":
    main()
