"""Step 6: Choose the smallest set that is as good as the best (one-standard-error rule).

For each OUTER fold (repeat 0), rank the variable groups using only that fold's
inner importance from step 4. Then train on the outer training set with the top-k
groups and score the untouched outer test fold. This is nested: the test fold never
influenced which variables were chosen.

Sets compared (same 5 outer folds, same CatBoost settings):
  top_k   for k in a grid, plus 'all' kept candidates
  stable  groups with a positive drop in all 3 inner fits of that outer fold
  stable_no_regulated  the stable set minus gender, marital, education, credit, ZIP
  old_team_set  the team's previous 42-feature set, refit with the same settings
One-standard-error rule: take the best mean AUC; choose the smallest top-k set whose
mean AUC is within one standard error (fold SD / sqrt(5)) of the best.
Output: outputs/step6_sets.csv, outputs/step6_chosen_features.csv
"""
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

from variable_selection.vs_common import CB_PARAMS, OUT, cats_in, folds, group_map, load_features

X, y, H, lab, hp = load_features()
kept = pd.read_csv(OUT / "step2_kept.csv").feature.tolist()
X = X[kept]
groups = group_map(kept)
fits = pd.read_csv(OUT / "step4_importance_by_fit.csv")
NO_REG = {"gender", "marital", "education", "credit", "zip"}
GRID = [3, 5, 7, 9, 12, 15, 20]

from experiments import newmodel_common as nc  # noqa: E402  the team's old feature set, same row order

OLD = nc.load()
assert (OLD["y"] == y).all(), "row order differs from the team harness"


def score(frame, cat, tr, va):
    m = CatBoostClassifier(cat_features=cat, **CB_PARAMS).fit(Pool(frame.iloc[tr], y[tr], cat_features=cat))
    return roc_auc_score(y[va], m.predict_proba(frame.iloc[va])[:, 1])


rows = []
for _, of, tr, va in [f for f in folds(y) if f[0] == 0]:
    t0 = time.time()
    f_imp = fits[fits.outer == of].groupby("group").drop_all.agg(["mean", lambda s: (s > 0).sum()])
    f_imp.columns = ["mean", "pos"]
    ranking = f_imp.sort_values("mean", ascending=False).index.tolist()
    sets = {f"top_{k}": ranking[:k] for k in GRID}
    sets["all"] = ranking
    stable = [g for g in ranking if f_imp.loc[g, "pos"] == 3 and f_imp.loc[g, "mean"] > 0]
    sets["stable"] = stable
    sets["stable_no_regulated"] = [g for g in stable if g not in NO_REG]
    for name, gs in sets.items():
        feats = [f for g in gs for f in groups[g]]
        rows.append(dict(set=name, outer=of, n_groups=len(gs), n_features=len(feats),
                         auc=score(X[feats], cats_in(feats), tr, va), groups="|".join(gs)))
    rows.append(dict(set="old_team_set", outer=of, n_groups=np.nan, n_features=OLD["X"].shape[1],
                     auc=score(OLD["X"], OLD["cat"], tr, va), groups=""))
    print(f"outer {of} done ({time.time() - t0:.0f}s)", flush=True)

res = pd.DataFrame(rows)
res.to_csv(OUT / "step6_by_fold.csv", index=False)
summ = res.groupby("set").agg(mean_auc=("auc", "mean"), sd=("auc", "std"),
                              n_groups=("n_groups", "mean"), n_features=("n_features", "mean"))
summ["se"] = summ.sd / np.sqrt(5)
ref = res[res.set == "all"].set_index("outer").auc
summ["paired_diff_vs_all"] = [(res[res.set == s].set_index("outer").auc - ref).mean() for s in summ.index]
order = [f"top_{k}" for k in GRID] + ["all", "stable", "stable_no_regulated", "old_team_set"]
summ = summ.reindex(order)
summ.to_csv(OUT / "step6_sets.csv")
print(summ.round(4).to_string())

curve = summ.loc[[f"top_{k}" for k in GRID] + ["all"]]
best = curve.mean_auc.idxmax()
limit = curve.loc[best, "mean_auc"] - curve.loc[best, "se"]
chosen_k = next(s for s in curve.index if curve.loc[s, "mean_auc"] >= limit)
print(f"\nBest set: {best} (AUC {curve.loc[best, 'mean_auc']:.4f}); one-SE limit {limit:.4f}; chosen: {chosen_k}")

# Final chosen groups: the groups that make the chosen size in at least 3 of 5 outer folds
k = len(groups) if chosen_k == "all" else int(chosen_k.split("_")[1])
picked = res[res.set == chosen_k].groups.str.split("|").explode().value_counts()
final_groups = picked[picked >= 3].index.tolist()
final = [f for g in final_groups for f in groups[g]]
pd.DataFrame({"feature": final, "group": [g for g in final_groups for _ in groups[g]]}).to_csv(
    OUT / "step6_chosen_features.csv", index=False)
print(f"Chosen groups ({len(final_groups)}): {final_groups}")
print(f"Chosen features ({len(final)}): {final}")
