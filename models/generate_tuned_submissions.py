"""Generate submissions from the tuned CatBoost (option7 search winner).

Produces two candidates, both refit on TRAIN + VALIDATION:
  1. submission_catboost_tuned.csv            -- tuned CatBoost alone (best val AUC 0.6909)
  2. submission_ensemble_xgb_tunedcat.csv     -- mean prob of tuned XGB + tuned CatBoost

CatBoost final-fit uses iterations with early stopping on an internal split of
the combined train+valid data.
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
SUB_DIR = qc.ROOT / "submissions"

CATBOOST_TUNED = dict(
    depth=4, learning_rate=0.02711192173185034, l2_leaf_reg=9.78971930344271,
    random_strength=0.05913837226220553, bagging_temperature=0.3290184523903844,
    border_count=90, min_data_in_leaf=38,
)


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep_cat(frame, cat_cols):
    out = frame.copy()
    for c in cat_cols:
        out[c] = out[c].astype("object").where(out[c].notna(), "__MISSING__").astype(str)
    return out


def _write(ids, proba, path, template_cols):
    sub = pd.DataFrame({"POLICY_ID": ids.reset_index(drop=True), "CONVERT_IND_PRED": proba})
    if sub.columns.tolist() != template_cols:
        raise ValueError("Submission columns do not match sample_submission.csv.")
    if sub["POLICY_ID"].duplicated().any() or len(sub) != len(ids):
        raise ValueError("Submission row/ID check failed.")
    if not np.isfinite(proba).all() or ((proba < 0) | (proba > 1)).any():
        raise ValueError("Invalid probabilities.")
    sub.to_csv(path, index=False, float_format="%.10f")
    print(f"  saved {len(sub):,} -> {path.name}  (mean={proba.mean():.4f})")


def main():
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
            raise ValueError(f"{name} columns misaligned.")

    X = pd.concat([train, valid], ignore_index=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    print(f"Final fit rows: {len(X):,}")
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]

    # --- tuned CatBoost ---
    Xc, hoc = _prep_cat(X, cat), _prep_cat(holdout, cat)
    idx_tr, idx_es = train_test_split(np.arange(len(y)), test_size=0.15,
                                      random_state=SEED, stratify=y)
    cat_model = CatBoostClassifier(
        cat_features=cat, iterations=3000, loss_function="Logloss", eval_metric="AUC",
        random_seed=SEED, verbose=False, thread_count=-1, od_type="Iter", od_wait=150,
        **CATBOOST_TUNED,
    )
    cat_model.fit(Pool(Xc.iloc[idx_tr], y.iloc[idx_tr], cat_features=cat),
                  eval_set=Pool(Xc.iloc[idx_es], y.iloc[idx_es], cat_features=cat),
                  use_best_model=True)
    print(f"CatBoost best_iteration: {cat_model.best_iteration_}")
    p_cat = cat_model.predict_proba(Pool(hoc, cat_features=cat))[:, 1]

    # --- tuned XGB (freq-enc ZIP) ---
    card = {c: X[c].nunique() for c in cat}
    high = [c for c in cat if card[c] > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if card[c] <= HIGH_CARD_THRESHOLD]
    xgb_model = _build_pipeline(X, high, low, num, "frequency", TUNED)
    xgb_model.fit(X, y)
    p_xgb = xgb_model.predict_proba(holdout)[:, 1]

    print(f"Holdout XGB vs CatBoost correlation: {np.corrcoef(p_xgb, p_cat)[0,1]:.3f}")
    template_cols = pd.read_csv(qc.ROOT / "sample_submission.csv").columns.tolist()
    print("\nWriting submissions:")
    _write(ho_pol["POLICY_ID"], p_cat, SUB_DIR / "submission_catboost_tuned.csv", template_cols)
    _write(ho_pol["POLICY_ID"], 0.5 * p_xgb + 0.5 * p_cat,
           SUB_DIR / "submission_ensemble_xgb_tunedcat.csv", template_cols)


if __name__ == "__main__":
    main()
