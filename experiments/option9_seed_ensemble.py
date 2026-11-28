"""Option 9: seed-averaged tuned CatBoost (variance reduction).

Feature engineering is exhausted (every new feature now hurts or is neutral), so
the remaining lever is model-side. Training the tuned CatBoost with several random
seeds and averaging the probabilities reduces variance and reliably nudges AUC up
without overfitting risk. Each seed gets its own internal early-stopping split.

Judged on validation vs the single-seed tuned CatBoost (0.6909).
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


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep(frame, cat):
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o


def _fit_predict(tr, va, y, cat, seed):
    i_tr, i_es = train_test_split(np.arange(len(y)), test_size=0.15,
                                  random_state=seed, stratify=y)
    m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss",
                           eval_metric="AUC", random_seed=seed, verbose=False,
                           thread_count=-1, od_type="Iter", od_wait=150, **CATBOOST_TUNED)
    m.fit(Pool(tr.iloc[i_tr], y.iloc[i_tr], cat_features=cat),
          eval_set=Pool(tr.iloc[i_es], y.iloc[i_es], cat_features=cat), use_best_model=True)
    return m.predict_proba(Pool(va, cat_features=cat))[:, 1]


def main():
    tr_pol = _read("train_policy")
    y = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    vy = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)

    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    cat = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    tr, va = _prep(train, cat), _prep(valid, cat)

    preds = []
    print(f"{'seeds averaged':<16}{'AUC':>9}")
    print("-" * 25)
    for i, s in enumerate(SEEDS, 1):
        preds.append(_fit_predict(tr, va, y, cat, s))
        avg = np.mean(preds, axis=0)
        auc = qc._metrics(vy, avg)["auc_roc"]
        single = qc._metrics(vy, preds[-1])["auc_roc"]
        print(f"{i:<16}{auc:>9.4f}   (this seed alone: {single:.4f})")


if __name__ == "__main__":
    main()
