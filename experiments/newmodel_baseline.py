"""Baseline for the new-model comparison: current best CatBoost on the frozen folds.

Same features and protocol as generate_catboost_best.py (inner 15% stratified
early-stopping split, tuned params), but scored on newmodel_common.folds() so the
candidates get a paired, fold-by-fold comparison. Saves OOF as 'baseline'.
"""

from __future__ import annotations

import json
import time

import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from experiments import newmodel_common as nc
from models.generate_tuned_submissions import CATBOOST_TUNED


def main():
    D = nc.load()
    X, y, cat = D["X"], D["y"], D["cat"]
    print(f"baseline: {len(y):,} policies, {X.shape[1]} features ({len(cat)} categorical)", flush=True)

    oof = np.full((nc.N_REPEATS, len(y)), np.nan)
    iters = []
    for r, f, tr, va in nc.folds(y):
        t0 = time.time()
        i_fit, i_es = train_test_split(tr, test_size=0.15, random_state=nc.SEED + f, stratify=y[tr])
        m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss", eval_metric="AUC",
                               random_seed=nc.SEED, verbose=False, thread_count=-1, od_type="Iter", od_wait=150,
                               **CATBOOST_TUNED)
        m.fit(Pool(X.iloc[i_fit], y[i_fit], cat_features=cat),
              eval_set=Pool(X.iloc[i_es], y[i_es], cat_features=cat), use_best_model=True)
        oof[r, va] = m.predict_proba(Pool(X.iloc[va], cat_features=cat))[:, 1]
        iters.append(int(m.best_iteration_))
        print(f"  r{r} f{f}: AUC {roc_auc_score(y[va], oof[r, va]):.4f}  iters {m.best_iteration_}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    nc.save_oof("baseline", oof)
    per_rep = [roc_auc_score(y, oof[r]) for r in range(nc.N_REPEATS)]
    print(f"baseline OOF AUC per repeat: {np.round(per_rep, 4).tolist()}  mean {np.mean(per_rep):.4f}", flush=True)
    json.dump({"best_iterations": iters}, open(nc.OOF_DIR / "newmodel_baseline_iters.json", "w"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
