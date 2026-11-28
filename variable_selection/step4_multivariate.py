"""Step 4: Multivariate importance with NESTED cross-validation.

Outer loop: the 5 folds of repeat 0 of the shared split. The outer test fold is
never used to judge importance; it is kept for step 6.
Inner loop: 3 folds inside each outer training set. For each inner fold we fit
CatBoost on all kept candidates, then shuffle each GROUP of related variables
together (e.g. AGE_MEAN, AGE_MIN, AGE_MAX) and measure the AUC drop on the inner
test rows, overall and within each era.

A group is STABLE if its drop is positive in at least 12 of the 15 inner fits.
Output: outputs/step4_importance_by_fit.csv, outputs/step4_group_importance.csv
"""
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from variable_selection.vs_common import CB_PARAMS, OUT, SEED, cats_in, folds, group_map, load_features

X, y, H, lab, hp = load_features()
kept = pd.read_csv(OUT / "step2_kept.csv").feature.tolist()
X = X[kept]
cat = cats_in(kept)
groups = group_map(kept)
era = X["ERA_2017"].to_numpy()
rng = np.random.default_rng(SEED)


def auc3(t, p, e):
    return roc_auc_score(t, p), roc_auc_score(t[e == 0], p[e == 0]), roc_auc_score(t[e == 1], p[e == 1])


rows = []
outer = [f for f in folds(y) if f[0] == 0]
for _, of, otr, _ in outer:
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED + of)
    for inf, (itr, iva) in enumerate(inner.split(otr, y[otr])):
        t0 = time.time()
        a, b = otr[itr], otr[iva]
        m = CatBoostClassifier(cat_features=cat, **CB_PARAMS).fit(Pool(X.iloc[a], y[a], cat_features=cat))
        Xv = X.iloc[b].copy()
        base = auc3(y[b], m.predict_proba(Xv)[:, 1], era[b])
        for g, cols in groups.items():
            drops = []
            for _ in range(2):
                Xp = Xv.copy()
                perm = rng.permutation(len(Xp))
                Xp[cols] = Xv[cols].to_numpy()[perm]
                drops.append(np.subtract(base, auc3(y[b], m.predict_proba(Xp)[:, 1], era[b])))
            d = np.mean(drops, axis=0)
            rows.append(dict(outer=of, inner=inf, group=g, drop_all=d[0], drop_2015_16=d[1], drop_2017_18=d[2]))
        print(f"outer {of} inner {inf}: base AUC {base[0]:.4f} ({time.time() - t0:.0f}s)", flush=True)

fits = pd.DataFrame(rows)
fits.to_csv(OUT / "step4_importance_by_fit.csv", index=False)
summ = fits.groupby("group").agg(
    mean_drop=("drop_all", "mean"), sd_drop=("drop_all", "std"),
    positive_fits=("drop_all", lambda s: int((s > 0).sum())),
    drop_2015_16=("drop_2015_16", "mean"), drop_2017_18=("drop_2017_18", "mean"))
summ["n_fits"] = fits.groupby("group").size()
summ["stable"] = summ.positive_fits >= 12
summ["features"] = [", ".join(groups[g]) for g in summ.index]
summ = summ.sort_values("mean_drop", ascending=False)
summ.to_csv(OUT / "step4_group_importance.csv")
pd.set_option("display.width", 200)
print(summ.drop(columns="features").round(4).to_string())
