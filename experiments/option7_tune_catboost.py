"""Option 7: deep CatBoost hyperparameter search (leak-free CV on train).

CatBoost is punching above its weight on the holdout (the ensemble jumped to
0.7136), so a tuned CatBoost is the live lever. Tuning uses StratifiedKFold CV
on TRAINING data only (roc_auc); validation is the final judge. We then evaluate
the tuned CatBoost alone and the XGB + tuned-CatBoost ensemble.

Baselines (validation): XGB 0.6846, untuned CatBoost 0.6841, ensemble 0.6867.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import randint, rankdata, uniform
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    ParameterSampler,
    StratifiedKFold,
    train_test_split,
)

from experiments.option2_encoding_xgboost import TUNED, _build_pipeline
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH_CARD_THRESHOLD = 20


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep_cat(frame, cat_cols):
    out = frame.copy()
    for c in cat_cols:
        out[c] = out[c].astype("object").where(out[c].notna(), "__MISSING__").astype(str)
    return out


def _xgb_proba(train, valid, y):
    cat = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num = [c for c in train.columns if c not in cat]
    card = {c: train[c].nunique() for c in cat}
    high = [c for c in cat if card[c] > HIGH_CARD_THRESHOLD]
    low = [c for c in cat if card[c] <= HIGH_CARD_THRESHOLD]
    model = _build_pipeline(train, high, low, num, "frequency", TUNED)
    model.fit(train, y)
    return model.predict_proba(valid)[:, 1]


def main():
    tr_pol = _read("train_policy")
    y = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    vy = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)

    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    cat_cols = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    tr_c, va_c = _prep_cat(train, cat_cols), _prep_cat(valid, cat_cols)

    param_dist = {
        "depth": randint(4, 9),
        "learning_rate": uniform(0.02, 0.08),
        "l2_leaf_reg": uniform(1.0, 9.0),
        "random_strength": uniform(0.0, 3.0),
        "bagging_temperature": uniform(0.0, 1.5),
        "border_count": randint(64, 255),
        "min_data_in_leaf": randint(10, 60),
    }
    candidates = list(ParameterSampler(param_dist, n_iter=25, random_state=SEED))
    folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(tr_c, y))

    def cv_auc(params):
        scores = []
        for tr_idx, va_idx in folds:
            model = CatBoostClassifier(
                cat_features=cat_cols, iterations=500, loss_function="Logloss",
                eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1,
                **params,
            )
            model.fit(Pool(tr_c.iloc[tr_idx], y.iloc[tr_idx], cat_features=cat_cols))
            p = model.predict_proba(Pool(tr_c.iloc[va_idx], cat_features=cat_cols))[:, 1]
            scores.append(roc_auc_score(y.iloc[va_idx], p))
        return float(np.mean(scores))

    results = []
    for i, params in enumerate(candidates, 1):
        score = cv_auc(params)
        results.append((score, params))
        print(f"[{i:2d}/{len(candidates)}] CV AUC={score:.4f}  "
              f"depth={params['depth']} lr={params['learning_rate']:.3f}")
    results.sort(key=lambda t: t[0], reverse=True)
    best_score, best = results[0]
    print("\n=== Best CV params ===")
    for k, v in sorted(best.items()):
        print(f"  {k:<20} {v}")
    print(f"Best CV roc_auc (3-fold, train): {best_score:.4f}")

    # Final tuned CatBoost with more iterations + early stopping on internal split.
    idx_tr, idx_es = train_test_split(np.arange(len(y)), test_size=0.15,
                                      random_state=SEED, stratify=y)
    tuned = CatBoostClassifier(
        cat_features=cat_cols, iterations=3000, loss_function="Logloss",
        eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1,
        od_type="Iter", od_wait=150, **best,
    )
    tuned.fit(tr_c.iloc[idx_tr], y.iloc[idx_tr],
              eval_set=(tr_c.iloc[idx_es], y.iloc[idx_es]), use_best_model=True)
    print(f"Tuned CatBoost best_iteration: {tuned.best_iteration_}")

    p_cat = tuned.predict_proba(va_c)[:, 1]
    p_xgb = _xgb_proba(train, valid, y)
    ens = 0.5 * p_xgb + 0.5 * p_cat
    rank = (rankdata(p_xgb) + rankdata(p_cat)) / (2 * len(p_xgb))

    rows = {
        "tuned XGB (ref)": qc._metrics(vy, p_xgb),
        "tuned CatBoost": qc._metrics(vy, p_cat),
        "Ensemble XGB+tunedCat (mean)": qc._metrics(vy, ens),
        "Ensemble XGB+tunedCat (rank)": qc._metrics(vy, rank),
    }
    print(f"\n{'model':<34}{'AUC':>9}{'prec@10':>9}{'lift':>8}")
    print("-" * 60)
    for name, m in rows.items():
        print(f"{name:<34}{m['auc_roc']:>9.4f}{m['precision_at_top_decile']:>9.4f}"
              f"{m['top_decile_lift']:>8.3f}")
    print("\nRef: untuned ensemble was 0.6867 (val).")


if __name__ == "__main__":
    main()
