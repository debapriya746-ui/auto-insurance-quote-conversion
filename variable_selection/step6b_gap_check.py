"""Step 6b: Loop back to step 1. Which old-set families carry signal the fresh list missed?

Step 6 showed the team's old 42-feature set beats the fresh candidate set on all 5
outer folds. Here we add ONE old family at a time to the fresh 'all' set and score
on the same untouched outer folds (repeat 0). A family that closes the gap is a
missed hypothesis, to be written into step 1 and rerun.
Output: outputs/step6b_gap_check.csv
"""
import time

import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

from variable_selection.vs_common import CB_PARAMS, OUT, cats_in, folds, load_features

X, y, H, lab, hp = load_features()
kept = pd.read_csv(OUT / "step2_kept.csv").feature.tolist()
X = X[kept].reset_index(drop=True)
from experiments import newmodel_common as nc  # noqa: E402

OLD = nc.load()
O = OLD["X"].reset_index(drop=True)

FAMILIES = {
    "full_zip": ["ZIP_CD"],
    "linked_vehicle_group": ["DRIVER_X_LINKED_VEHICLE_GROUP"],
    "vehicle_rows": ["VEHICLE_record_count"],
    "price_bin": ["PRICE_BIN5"],
    "spreads": ["DRIVER_DRIVER_AGE_MONTHS_std", "DRIVER_ACCIDENT_FREE_YRS_std",
                "DRIVER_COMMUTE_MILES_DAILY_std", "VEHICLE_VEHICLE_AGE_std"],
    "vehicle_safety_minmax": ["VEHICLE_SAFETY_FEATURE_SCORE_min", "VEHICLE_SAFETY_FEATURE_SCORE_max"],
    "primary_driver": [c for c in O.columns if c.startswith("PRIMDRV_")] + ["HAS_DEPENDENT_DRIVER", "N_DEPENDENT_DRIVERS"],
}
FAMILIES["all_old_families"] = sorted({c for v in FAMILIES.values() for c in v})

rows = []
for _, of, tr, va in [f for f in folds(y) if f[0] == 0]:
    t0 = time.time()
    for name, cols in {"fresh_all": [], **FAMILIES}.items():
        F = pd.concat([X, O[cols].add_prefix("OLD_")], axis=1)
        cat = cats_in(kept) + ["OLD_" + c for c in cols if c in OLD["cat"]]
        m = CatBoostClassifier(cat_features=cat, **CB_PARAMS).fit(Pool(F.iloc[tr], y[tr], cat_features=cat))
        rows.append(dict(outer=of, set=name, auc=roc_auc_score(y[va], m.predict_proba(F.iloc[va])[:, 1])))
    print(f"outer {of} done ({time.time() - t0:.0f}s)", flush=True)

res = pd.DataFrame(rows)
p = res.pivot_table(index="outer", columns="set", values="auc")
step6 = pd.read_csv(OUT / "step6_by_fold.csv")
p["old_team_set"] = step6[step6.set == "old_team_set"].set_index("outer").auc
summ = pd.DataFrame({"mean_auc": p.mean(),
                     "gain_vs_fresh": (p.sub(p["fresh_all"], axis=0)).mean(),
                     "wins_vs_fresh": (p.sub(p["fresh_all"], axis=0) > 0).sum()}).sort_values("mean_auc", ascending=False)
summ.to_csv(OUT / "step6b_gap_check.csv")
print(summ.round(4).to_string())
