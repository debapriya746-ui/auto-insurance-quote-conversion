"""Repeated-CV CatBoost tuning (conservative; avoids Optuna's meta-overfit).

Optuna overfit by optimizing a SINGLE 3-fold split. Here each candidate is scored
by REPEATED CV (2 repeats x 3 folds = 6 evaluations, averaged), so the objective
is stable and the winner generalizes. Regularization-favoring search space (low-
signal data). Reports mean +/- std; picks the best stable config, then evaluates
it on the standard 5-fold OOF to compare against the current CATBOOST_TUNED (0.6991).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import randint, uniform
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold

from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
OUT = qc.ROOT / "configs" / "catboost_repeatedcv_best.json"


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    X = pd.concat([train, valid], ignore_index=True)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    Xp = X.copy()
    for c in cat:
        Xp[c] = Xp[c].astype("object").where(Xp[c].notna(), "__MISSING__").astype(str)

    # repeated CV splits (2 repeats x 3 folds)
    rep_splits = []
    for rs in (SEED, 1234):
        rep_splits += list(StratifiedKFold(3, shuffle=True, random_state=rs).split(Xp, y))

    def repeated_cv(params):
        scores = []
        for ti, vi in rep_splits:
            m = CatBoostClassifier(cat_features=cat, iterations=400, loss_function="Logloss",
                                   eval_metric="AUC", random_seed=SEED, verbose=False,
                                   thread_count=-1, **params)
            m.fit(Pool(Xp.iloc[ti], y.iloc[ti], cat_features=cat))
            scores.append(roc_auc_score(y.iloc[vi], m.predict_proba(Pool(Xp.iloc[vi], cat_features=cat))[:, 1]))
        return float(np.mean(scores)), float(np.std(scores))

    space = {
        "depth": randint(4, 8),
        "learning_rate": uniform(0.02, 0.04),
        "l2_leaf_reg": uniform(3.0, 17.0),
        "random_strength": uniform(0.0, 3.0),
        "bagging_temperature": uniform(0.0, 1.5),
        "border_count": randint(64, 254),
        "min_data_in_leaf": randint(10, 80),
    }
    cands = list(ParameterSampler(space, n_iter=18, random_state=SEED))

    results = []
    # include current tuned config as the baseline reference
    bm, bs = repeated_cv(CATBOOST_TUNED)
    print(f"[baseline CATBOOST_TUNED] repeatedCV {bm:.4f} +/- {bs:.4f}", flush=True)
    for i, p in enumerate(cands, 1):
        m, s = repeated_cv(p)
        results.append((m, s, p))
        print(f"[{i:2d}/18] {m:.4f} +/- {s:.4f}", flush=True)
    results.sort(key=lambda t: t[0], reverse=True)

    print("\nTop 5 by repeated-CV mean:", flush=True)
    for m, s, p in results[:5]:
        print(f"  {m:.4f} +/- {s:.4f}  depth={p['depth']} lr={p['learning_rate']:.3f} l2={p['l2_leaf_reg']:.1f}", flush=True)
    best_m, best_s, best_p = results[0]
    improved = best_m > bm
    print(f"\nBest repeatedCV {best_m:.4f} vs baseline {bm:.4f}  -> {'BETTER' if improved else 'not better'}", flush=True)

    # Standard 5-fold OOF for the winner, comparable to 0.6991
    chosen = best_p if improved else CATBOOST_TUNED
    oof = np.zeros(len(y))
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xp, y):
        m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                               eval_metric="AUC", random_seed=SEED, verbose=False,
                               thread_count=-1, **chosen)
        m.fit(Pool(Xp.iloc[ti], y.iloc[ti], cat_features=cat))
        oof[vi] = m.predict_proba(Pool(Xp.iloc[vi], cat_features=cat))[:, 1]
    print(f"\nChosen config 5-fold OOF: {roc_auc_score(y, oof):.4f}  (current tuned = 0.6991)", flush=True)
    OUT.write_text(json.dumps({"chosen": chosen, "improved_over_baseline": improved,
                               "repeatedcv_best": best_m, "repeatedcv_baseline": bm,
                               "oof5": roc_auc_score(y, oof)}, indent=2, default=float))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
