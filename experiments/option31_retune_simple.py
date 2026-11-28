"""Re-tune CatBoost specifically for the 38-feature simple_plus set (carefully).

CATBOOST_TUNED was tuned on 107 features; here we check whether different settings
suit the 38-feature simple model. Conservative to avoid the Optuna overfit trap:
random search over a regularization-favoring space, each candidate scored by
5-fold CV OOF AUC (stable), compared to the current config on the SAME features.
Adopt only if it beats baseline consistently.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import randint, uniform
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold

from experiments.option30_retest_primary_state import _primary_driver
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]
DROP = ["DRIVER_DRIVER_AGE_MONTHS_mean", "DRIVER_DRIVER_AGE_MONTHS_std", "VEHICLE_DEPRECIATION_FACTOR_max"]
FEATS = [c for c in STABLE if c not in DROP]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _build(pol, d, v):
    base = xgb._build_features(pol, d, v).reset_index(drop=True)[FEATS]
    return pd.concat([base, _primary_driver(d, pol["POLICY_ID"])], axis=1)


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    X = pd.concat([_build(tr_pol, _read("train_drivers"), _read("train_vehicles")),
                   _build(va_pol, _read("valid_drivers"), _read("valid_vehicles"))], ignore_index=True)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for c in cat:
        X[c] = X[c].astype("object").where(X[c].notna(), "__MISSING__").astype(str)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))

    def cv_auc(params, iters=400):
        oof = np.zeros(len(y)); fa = []
        for ti, vi in folds:
            m = CatBoostClassifier(cat_features=cat, iterations=iters, loss_function="Logloss",
                                   eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1, **params)
            m.fit(Pool(X.iloc[ti], y.iloc[ti], cat_features=cat))
            p = m.predict_proba(Pool(X.iloc[vi], cat_features=cat))[:, 1]
            oof[vi] = p; fa.append(roc_auc_score(y.iloc[vi], p))
        return roc_auc_score(y, oof), np.mean(fa), np.std(fa)

    base = cv_auc(CATBOOST_TUNED)
    print(f"[baseline CATBOOST_TUNED on 38 feats] OOF {base[0]:.4f}  fold {base[1]:.4f} +/- {base[2]:.4f}\n", flush=True)

    space = {"depth": randint(3, 7), "learning_rate": uniform(0.02, 0.04),
             "l2_leaf_reg": uniform(5.0, 15.0), "random_strength": uniform(0.0, 3.0),
             "bagging_temperature": uniform(0.0, 1.5), "border_count": randint(64, 200),
             "min_data_in_leaf": randint(20, 80)}
    cands = list(ParameterSampler(space, n_iter=20, random_state=SEED))
    results = []
    for i, p in enumerate(cands, 1):
        a, fm, fs = cv_auc(p)
        results.append((a, fs, p))
        print(f"[{i:2d}/20] OOF {a:.4f}  fold +/-{fs:.4f}  depth={p['depth']} lr={p['learning_rate']:.3f} l2={p['l2_leaf_reg']:.1f}", flush=True)
    results.sort(key=lambda t: t[0], reverse=True)
    best_a, best_sd, best_p = results[0]
    print(f"\nBest search OOF {best_a:.4f} (baseline {base[0]:.4f}, delta {best_a-base[0]:+.4f})", flush=True)
    print("Best params:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in best_p.items()}), flush=True)
    if best_a > base[0] + 0.0005:
        json.dump(best_p, open(qc.ROOT / "configs" / "catboost_simple_retuned.json", "w"), indent=2, default=float)
        print("-> Meaningful gain; saved catboost_simple_retuned.json", flush=True)
    else:
        print("-> Within noise; keep CATBOOST_TUNED.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
