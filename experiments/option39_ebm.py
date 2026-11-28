"""Option 39: Explainable Boosting Machine (GA2M) on the baseline policy features.

EBM = cyclic gradient boosting of one shape function per feature + a small number
of automatically-detected pairwise interactions, bagged (outer_bags) with internal
early stopping. The additive structure is a strong built-in regularizer - a
different bias from depth-4 CatBoost, so it is a candidate both standalone and for
blending. Same features as the baseline EXCEPT raw ZIP_CD (thousands of levels;
EBM would fit a per-level shape = exactly the ZIP noise we diagnosed); ZIP3 stays.
Decided before running. Frozen folds from newmodel_common.
"""

from __future__ import annotations

import time

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score

from experiments import newmodel_common as nc

EBM_PARAMS = dict(interactions=10, outer_bags=8, max_bins=256, learning_rate=0.015,
                  min_samples_leaf=4, random_state=nc.SEED, n_jobs=-1)
DROP = ["ZIP_CD"]


def make_ebm(X, cat):
    types = ["nominal" if c in cat else "continuous" for c in X.columns]
    return ExplainableBoostingClassifier(feature_types=types, **EBM_PARAMS)


def main():
    D = nc.load()
    X, y = D["X"].drop(columns=DROP), D["y"]
    cat = [c for c in D["cat"] if c not in DROP]
    print(f"EBM: {len(y):,} policies, {X.shape[1]} features ({len(cat)} nominal), params {EBM_PARAMS}", flush=True)

    oof = np.full((nc.N_REPEATS, len(y)), np.nan)
    for r, f, tr, va in nc.folds(y):
        t0 = time.time()
        m = make_ebm(X, cat).fit(X.iloc[tr], y[tr])
        oof[r, va] = m.predict_proba(X.iloc[va])[:, 1]
        print(f"  r{r} f{f}: AUC {roc_auc_score(y[va], oof[r, va]):.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if r == 0 and f == 0:
            pairs = [n for n in m.term_names_ if " & " in n]
            print(f"    interactions picked (fold 0): {pairs}", flush=True)

    nc.save_oof("ebm", oof)
    per = [roc_auc_score(y, oof[k]) for k in range(nc.N_REPEATS)]
    print(f"EBM OOF AUC per repeat: {np.round(per, 4).tolist()}  mean {np.mean(per):.4f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
