"""Generate the ensemble submission: tuned XGBoost + CatBoost.

Best config found: rank-average of (tuned XGB + frequency-encoded ZIP) and
(CatBoost with native categoricals). Validation AUC 0.6867 vs 0.6846 best single.
Both base models are refit on TRAIN + VALIDATION (all labeled data) and score the
holdout; CatBoost early-stops on an internal split of the combined data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

from experiments.option2_encoding_xgboost import TUNED, _build_pipeline
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH_CARD_THRESHOLD = 20
OUT = qc.ROOT / "submissions" / "submission_ensemble_xgb_catboost.csv"


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep_cat(frame, cat_cols):
    out = frame.copy()
    for c in cat_cols:
        out[c] = out[c].astype("object").where(out[c].notna(), "__MISSING__").astype(str)
    return out


def main():
    # --- assemble train + validation (all labeled data) ---
    tr_pol = _read("train_policy")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    ho_pol = _read("holdout_features")

    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    holdout = xgb._build_features(ho_pol, _read("holdout_drivers"), _read("holdout_vehicles"))
    for name, f in (("validation", valid), ("holdout", holdout)):
        if f.columns.tolist() != train.columns.tolist():
            raise ValueError(f"{name} columns do not align with training.")

    X = pd.concat([train, valid], ignore_index=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    print(f"Final fit rows: {len(X):,} (train {len(train):,} + valid {len(valid):,})")

    # --- model 1: tuned XGBoost + frequency-encoded ZIP ---
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    card = {c: X[c].nunique() for c in cat}
    high = [c for c in cat if card[c] > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if card[c] <= HIGH_CARD_THRESHOLD]
    xgb_model = _build_pipeline(X, high, low, num, "frequency", TUNED)
    xgb_model.fit(X, y)
    p_xgb = xgb_model.predict_proba(holdout)[:, 1]

    # --- model 2: CatBoost native categoricals ---
    Xc = _prep_cat(X, cat)
    hoc = _prep_cat(holdout, cat)
    idx_tr, idx_es = train_test_split(np.arange(len(y)), test_size=0.15,
                                      random_state=SEED, stratify=y)
    cat_model = CatBoostClassifier(
        iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=6.0,
        loss_function="Logloss", eval_metric="AUC", random_seed=SEED,
        od_type="Iter", od_wait=100, verbose=False,
    )
    cat_model.fit(
        Pool(Xc.iloc[idx_tr], y.iloc[idx_tr], cat_features=cat),
        eval_set=Pool(Xc.iloc[idx_es], y.iloc[idx_es], cat_features=cat),
        use_best_model=True,
    )
    print(f"CatBoost best_iteration: {cat_model.best_iteration_}")
    p_cat = cat_model.predict_proba(Pool(hoc, cat_features=cat))[:, 1]

    # --- ensemble: mean of probabilities (AUC-equivalent to rank-avg here, but
    #     keeps probability-like values that are safe on any metric) ---
    print(f"Holdout XGB vs CatBoost correlation: {np.corrcoef(p_xgb, p_cat)[0,1]:.3f}")
    ensemble = 0.5 * p_xgb + 0.5 * p_cat

    submission = pd.DataFrame(
        {"POLICY_ID": ho_pol["POLICY_ID"].reset_index(drop=True),
         "CONVERT_IND_PRED": ensemble}
    )
    template = pd.read_csv(qc.ROOT / "sample_submission.csv")
    if submission.columns.tolist() != template.columns.tolist():
        raise ValueError("Submission columns do not match sample_submission.csv.")
    if submission["POLICY_ID"].duplicated().any() or len(submission) != len(ho_pol):
        raise ValueError("Submission row/ID check failed.")
    if not np.isfinite(ensemble).all() or ((ensemble < 0) | (ensemble > 1)).any():
        raise ValueError("Ensemble scores invalid.")

    submission.to_csv(OUT, index=False, float_format="%.10f")
    print(f"\nSaved {len(submission):,} predictions to {OUT}")
    print(f"Score summary: min={ensemble.min():.4f}, mean={ensemble.mean():.4f}, "
          f"max={ensemble.max():.4f}")


if __name__ == "__main__":
    main()
