"""Option 14: serious Bayesian (Optuna/TPE) hyperparameter search for CatBoost.

Our winning CatBoost came from only 25 RANDOM trials. Optuna's TPE sampler guides
the search and explores a wider space over 60 trials, 3-fold CV roc_auc on TRAIN
(leak-free; validation is the final judge). Writes the best params to
catboost_optuna_best.json and reports the best config's validation AUC plus the
CatBoost+GLM blend.
"""

from __future__ import annotations

import json

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from experiments.option10_glm import _glm
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
OUT_PARAMS = qc.ROOT / "configs" / "catboost_optuna_best.json"


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _prep(frame, cat):
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tr_pol = _read("train_policy")
    y = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    vy = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)

    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    cat = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    tr_c, va_c = _prep(train, cat), _prep(valid, cat)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(tr_c, y))

    def objective(trial):
        params = dict(
            depth=trial.suggest_int("depth", 4, 9),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 15.0),
            random_strength=trial.suggest_float("random_strength", 0.0, 5.0),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 2.0),
            border_count=trial.suggest_int("border_count", 32, 255),
            min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 5, 80),
        )
        scores = []
        for tr_idx, va_idx in folds:
            m = CatBoostClassifier(cat_features=cat, iterations=700, loss_function="Logloss",
                                   eval_metric="AUC", random_seed=SEED, verbose=False,
                                   thread_count=-1, od_type="Iter", od_wait=60, **params)
            m.fit(Pool(tr_c.iloc[tr_idx], y.iloc[tr_idx], cat_features=cat),
                  eval_set=Pool(tr_c.iloc[va_idx], y.iloc[va_idx], cat_features=cat),
                  use_best_model=True)
            scores.append(roc_auc_score(y.iloc[va_idx],
                                        m.predict_proba(Pool(tr_c.iloc[va_idx], cat_features=cat))[:, 1]))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    n_trials = 60
    for i in range(n_trials):
        study.optimize(objective, n_trials=1)
        if (i + 1) % 5 == 0:
            print(f"[{i+1}/{n_trials}] best CV AUC so far: {study.best_value:.4f}", flush=True)

    best = study.best_params
    print(f"\nBest CV AUC: {study.best_value:.4f}", flush=True)
    print("Best params:", json.dumps(best, indent=2), flush=True)
    OUT_PARAMS.write_text(json.dumps(best, indent=2))

    # Evaluate best on validation + blend with GLM.
    i_tr, i_es = train_test_split(np.arange(len(y)), test_size=0.15, random_state=SEED, stratify=y)
    m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss",
                           eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1,
                           od_type="Iter", od_wait=150, **best)
    m.fit(Pool(tr_c.iloc[i_tr], y.iloc[i_tr], cat_features=cat),
          eval_set=Pool(tr_c.iloc[i_es], y.iloc[i_es], cat_features=cat), use_best_model=True)
    p_cat = m.predict_proba(Pool(va_c, cat_features=cat))[:, 1]
    glm = _glm(train); glm.fit(train, y); p_glm = glm.predict_proba(valid)[:, 1]

    a = lambda p: roc_auc_score(vy, p)
    print(f"\nNew CatBoost val AUC:        {a(p_cat):.4f}  (prev tuned 0.6909)", flush=True)
    print(f"New Cat + 0.15 GLM val AUC:  {a(0.85*p_cat+0.15*p_glm):.4f}  (prev blend 0.6920)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
