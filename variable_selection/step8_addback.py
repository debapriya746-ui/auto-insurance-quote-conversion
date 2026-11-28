"""Step 8: Add the dropped features back. Does AUC go up or down?

Same CatBoost settings, all 15 frozen folds (5 folds x 3 repeats).
Sets: kept 16; kept + 11 no-signal; kept + 10 weak/unstable; kept + 6 stable-not-needed; kept + all 27.
Output: outputs/step8_addback.csv
"""
import time

import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

from variable_selection.vs_common import CB_PARAMS, OUT, cats_in, folds, load_features

X, y, H, lab, hp = load_features()
KEPT = pd.read_csv(OUT / "step6_chosen_features.csv").feature.tolist()
NO_SIGNAL = ["PRIOR_CLAIMS_CNT", "MULTI_QUOTE_IND", "TOTAL_NUM_VEH", "QUOTE_CHANNEL", "VEH_AGE_MEAN",
             "VEH_AGE_MAX", "VEH_SAFETY_MEAN", "ANTI_THEFT_SHARE", "GARAGE_SHARE", "QUOTE_MONTH", "PRIMARY_PARKING"]
WEAK = ["CREDIT_SCORE", "HOME_POLICY_IND", "MALE_SHARE", "TELEMATICS_SHARE", "COMMUTE_MEAN", "MILEAGE_MEAN",
        "FINANCED_SHARE", "DAYS_TO_FOLLOWUP", "MARRIED_SHARE", "VEH_PER_DRIVER"]
STABLE_EXTRA = ["OWNER_SHARE", "DEPENDENT_CNT", "NUM_DRIVERS", "PRIMARY_MAKE", "SAFETY_RATING_MEAN", "ACCIDENT_FREE_MIN"]
SETS = {"kept_16": KEPT, "kept+no_signal_11": KEPT + NO_SIGNAL, "kept+weak_10": KEPT + WEAK,
        "kept+stable_extra_6": KEPT + STABLE_EXTRA, "kept+all_27": KEPT + NO_SIGNAL + WEAK + STABLE_EXTRA}

rows = []
for rep, of, tr, va in folds(y):
    t0 = time.time()
    for name, feats in SETS.items():
        cat = cats_in(feats)
        m = CatBoostClassifier(cat_features=cat, **CB_PARAMS).fit(Pool(X[feats].iloc[tr], y[tr], cat_features=cat))
        rows.append(dict(rep=rep, outer=of, set=name, auc=roc_auc_score(y[va], m.predict_proba(X[feats].iloc[va])[:, 1])))
    print(f"rep {rep} fold {of} done ({time.time() - t0:.0f}s)", flush=True)

res = pd.DataFrame(rows)
p = res.pivot_table(index=["rep", "outer"], columns="set", values="auc")
d = p.sub(p["kept_16"], axis=0)
summ = pd.DataFrame({"mean_auc": p.mean(), "diff_vs_kept": d.mean(), "sd_diff": d.std(),
                     "folds_better": (d > 0).sum(), "n_folds": len(p)})
summ.to_csv(OUT / "step8_addback.csv")
print(summ.round(4).to_string())
