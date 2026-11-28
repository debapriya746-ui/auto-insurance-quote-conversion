"""Generate the seed-averaged tuned-CatBoost submission (most robust candidate).

Trains the tuned CatBoost with 5 random seeds, each refit on TRAIN + VALIDATION
with its own internal early-stopping split, and averages the holdout probabilities.
Reduces seed variance (individual seeds swing ~0.006 AUC on validation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEEDS = [2026, 7, 42, 123, 2025]
OUT = qc.ROOT / "submissions" / "submission_catboost_seedavg.csv"


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep(frame, cat):
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o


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
    if holdout.columns.tolist() != train.columns.tolist() or valid.columns.tolist() != train.columns.tolist():
        raise ValueError("Feature columns misaligned.")

    X = pd.concat([train, valid], ignore_index=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    Xc, hoc = _prep(X, cat), _prep(holdout, cat)
    print(f"Final fit rows: {len(X):,}; averaging {len(SEEDS)} seeds")

    preds = []
    for s in SEEDS:
        i_tr, i_es = train_test_split(np.arange(len(y)), test_size=0.15,
                                      random_state=s, stratify=y)
        m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss",
                               eval_metric="AUC", random_seed=s, verbose=False,
                               thread_count=-1, od_type="Iter", od_wait=150, **CATBOOST_TUNED)
        m.fit(Pool(Xc.iloc[i_tr], y.iloc[i_tr], cat_features=cat),
              eval_set=Pool(Xc.iloc[i_es], y.iloc[i_es], cat_features=cat), use_best_model=True)
        preds.append(m.predict_proba(Pool(hoc, cat_features=cat))[:, 1])
        print(f"  seed {s:>5}: best_iter={m.best_iteration_}")

    proba = np.mean(preds, axis=0)
    sub = pd.DataFrame({"POLICY_ID": ho_pol["POLICY_ID"].reset_index(drop=True),
                        "CONVERT_IND_PRED": proba})
    template = pd.read_csv(qc.ROOT / "sample_submission.csv").columns.tolist()
    if sub.columns.tolist() != template or sub["POLICY_ID"].duplicated().any() or len(sub) != len(ho_pol):
        raise ValueError("Submission validation failed.")
    if not np.isfinite(proba).all() or ((proba < 0) | (proba > 1)).any():
        raise ValueError("Invalid probabilities.")
    sub.to_csv(OUT, index=False, float_format="%.10f")
    print(f"\nSaved {len(sub):,} -> {OUT}  (mean={proba.mean():.4f})")


if __name__ == "__main__":
    main()
