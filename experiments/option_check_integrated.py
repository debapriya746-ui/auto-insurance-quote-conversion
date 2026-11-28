"""Integrated check: geo/price features + vehicle identity in ONE CatBoost.

Combines the two strongest independent leads - the geo/price best set (ZIP3 +
price quintile + primary driver, CV 0.7052) and full vehicle MAKE_MODEL identity
(generate_catboost_vehicle_id) - and scores the union with 5-fold CV OOF AUC on
train + validation pooled. Tells us whether the two leads stack or overlap.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from models.generate_catboost_vehicle_id import _build
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc

SEED = 2026


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def main():
    tp, vp = _read("train_policy"), _read("valid_features")

    # Labels: train target is in the policy file, validation target is separate.
    y_train = tp["CONVERT_IND"].astype(int).reset_index(drop=True)
    valid_target = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_valid = valid_target.reindex(vp["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_train, y_valid], ignore_index=True)

    # Price quintile edges from the pooled labeled data (label-free).
    all_price = pd.concat(
        [pd.to_numeric(tp["QUOTED_AMT"], errors="coerce"),
         pd.to_numeric(vp["QUOTED_AMT"], errors="coerce")],
        ignore_index=True,
    )
    edges = list(all_price.quantile([0, 0.2, 0.4, 0.6, 0.8, 1.0]).to_numpy())
    edges[0], edges[-1] = -np.inf, np.inf

    X = pd.concat(
        [_build(tp, _read("train_drivers"), _read("train_vehicles"), edges),
         _build(vp, _read("valid_drivers"), _read("valid_vehicles"), edges)],
        ignore_index=True,
    )
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for c in cat:
        X[c] = X[c].astype("object").where(X[c].notna(), "__MISSING__").astype(str)

    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        model = CatBoostClassifier(
            cat_features=cat, iterations=450, loss_function="Logloss", eval_metric="AUC",
            random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED,
        )
        model.fit(Pool(X.iloc[tr], y.iloc[tr], cat_features=cat))
        oof[va] = model.predict_proba(Pool(X.iloc[va], cat_features=cat))[:, 1]

    print(f"Integrated (geo+price+vehicle-id, {X.shape[1]} features) CV OOF AUC: "
          f"{roc_auc_score(y, oof):.4f}  (geo/price base 0.7052)")


if __name__ == "__main__":
    main()
