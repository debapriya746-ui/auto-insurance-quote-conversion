"""Step 11: Face-validity test. Keep a business feature if it does not hurt the model (non-inferiority).

Base = 16 kept features + 6 stable extras (these passed as a group in step 8).
Each business feature is added ON ITS OWN, raw and in business bins. 10-fold CV, seed 2026.
Pass rule (fixed in advance):
  mean AUC change >= -0.0005  AND  fold SD <= 1.10 x base fold SD
Then all passing features are added together and checked once more.
Output: outputs/step11_face_validity.csv, outputs/step11_final_set.csv
"""
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from variable_selection.vs_common import CB_PARAMS, OUT, SEED, cats_in, load_features

X, y, H, lab, hp = load_features()
X, lab = X.reset_index(drop=True), lab.reset_index(drop=True)
KEPT = pd.read_csv(OUT / "step6_chosen_features.csv").feature.tolist()
EXTRA6 = ["OWNER_SHARE", "DEPENDENT_CNT", "NUM_DRIVERS", "PRIMARY_MAKE", "SAFETY_RATING_MEAN", "ACCIDENT_FREE_MIN"]
BASE = KEPT + EXTRA6

# ---------- business re-mappings (no target used) ----------
X["CREDIT_TIER"] = pd.cut(X.CREDIT_SCORE, [-np.inf, 599, 699, np.inf], labels=["<600", "600-699", "700+"]).astype(object).fillna("MISSING").astype(str)
X["CLAIMS_BIN"] = pd.cut(X.PRIOR_CLAIMS_CNT, [-np.inf, 0, 1, np.inf], labels=["0", "1", "2+"]).astype(object).fillna("MISSING").astype(str)
X["BUNDLE_HOME_DISCOUNT"] = ((X.HOME_POLICY_IND == "Y") & (X.DISCOUNT_IND == "Yes")).map({True: "Y", False: "N"})
X["TEEN_DRIVER"] = (X.AGE_MIN < 21).map({True: "Y", False: "N"})
X["FAST_FOLLOWUP"] = (X.DAYS_TO_FOLLOWUP <= 7).map({True: "Y", False: "N"})
X["MARRIED_HH"] = (X.MARRIED_SHARE >= 0.5).map({True: "Y", False: "N"})
X["TELEMATICS_ANY"] = (X.TELEMATICS_SHARE > 0).map({True: "Y", False: "N"})
for c in ["NUM_OWNED_VEH", "NUM_LOANED_VEH", "NUM_LEASED_VEH"]:
    X[c] = pd.to_numeric(lab[c], errors="coerce").values
NEW_CAT = ["CREDIT_TIER", "CLAIMS_BIN", "BUNDLE_HOME_DISCOUNT", "TEEN_DRIVER", "FAST_FOLLOWUP", "MARRIED_HH", "TELEMATICS_ANY"]

CANDS = {
    "credit (raw)": ["CREDIT_SCORE"], "credit tiers": ["CREDIT_TIER"],
    "home policy": ["HOME_POLICY_IND"], "home x discount bundle": ["BUNDLE_HOME_DISCOUNT"],
    "prior claims (raw)": ["PRIOR_CLAIMS_CNT"], "prior claims 0/1/2+": ["CLAIMS_BIN"],
    "quote channel": ["QUOTE_CHANNEL"], "multi-quote shopper": ["MULTI_QUOTE_IND"],
    "marital share": ["MARRIED_SHARE"], "married household flag": ["MARRIED_HH"],
    "telematics share": ["TELEMATICS_SHARE"], "telematics any": ["TELEMATICS_ANY"],
    "teen driver flag": ["TEEN_DRIVER"], "follow-up days": ["DAYS_TO_FOLLOWUP"], "fast follow-up (<=7d)": ["FAST_FOLLOWUP"],
    "owned/loaned/leased counts": ["NUM_OWNED_VEH", "NUM_LOANED_VEH", "NUM_LEASED_VEH"],
}


def cats(f):
    return cats_in([c for c in f if c not in NEW_CAT]) + [c for c in f if c in NEW_CAT]


skf = list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y))


CACHE = OUT / "step11_cache.pkl"
cache = pd.read_pickle(CACHE) if CACHE.exists() else {}


def cv(feats):
    key = "|".join(feats)
    if key in cache:
        return cache[key]
    c = cats(feats)
    out = []
    for tr, va in skf:
        m = CatBoostClassifier(cat_features=c, **CB_PARAMS).fit(Pool(X[feats].iloc[tr], y[tr], cat_features=c))
        out.append(roc_auc_score(y[va], m.predict_proba(Pool(X[feats].iloc[va], cat_features=c))[:, 1]))
    cache[key] = np.array(out)
    pd.to_pickle(cache, CACHE)
    return cache[key]


t0 = time.time()
base = cv(BASE)
print(f"base ({len(BASE)} features): {base.mean():.4f} sd {base.std(ddof=1):.4f}  ({time.time() - t0:.0f}s)", flush=True)
rows = []
for name, cols in CANDS.items():
    a = cv(BASE + cols); d = a - base
    ok = bool(d.mean() >= -0.0005 and a.std(ddof=1) <= 1.10 * base.std(ddof=1))
    rows.append(dict(candidate=name, columns="|".join(cols), auc=a.mean(), change=d.mean(), sd_change=d.std(ddof=1),
                     folds_better=int((d > 0).sum()), fold_sd=a.std(ddof=1), passes=ok))
    print(f"{name:28s} {a.mean():.4f}  change {d.mean():+.4f}  better {int((d > 0).sum())}/10  pass={ok}  "
          f"({time.time() - t0:.0f}s)", flush=True)
res = pd.DataFrame(rows)

# among raw vs binned versions of the same idea, keep the better passing one
pairs = [("credit (raw)", "credit tiers"), ("prior claims (raw)", "prior claims 0/1/2+"),
         ("marital share", "married household flag"), ("telematics share", "telematics any"),
         ("follow-up days", "fast follow-up (<=7d)"), ("home policy", "home x discount bundle")]
chosen = set(res.loc[res.passes, "candidate"])
for a_, b_ in pairs:
    if a_ in chosen and b_ in chosen:
        chosen.discard(min((a_, b_), key=lambda k: res.set_index("candidate").loc[k, "change"]))
final_cols = BASE + [c for n in CANDS if n in chosen for c in CANDS[n]]
fin = cv(final_cols); d = fin - base
summary = dict(candidate="ALL PASSING TOGETHER", columns="|".join(sorted(chosen)), auc=fin.mean(), change=d.mean(),
               sd_change=d.std(ddof=1), folds_better=int((d > 0).sum()), fold_sd=fin.std(ddof=1),
               passes=bool(d.mean() >= -0.0005 and fin.std(ddof=1) <= 1.10 * base.std(ddof=1)))
res = pd.concat([pd.DataFrame([dict(candidate="BASE (16 kept + 6 extras)", columns="", auc=base.mean(), change=0.0,
                                    sd_change=0.0, folds_better=0, fold_sd=base.std(ddof=1), passes=True)]),
                 res, pd.DataFrame([summary])], ignore_index=True)
res.to_csv(OUT / "step11_face_validity.csv", index=False)
pd.DataFrame({"feature": final_cols}).to_csv(OUT / "step11_final_set.csv", index=False)
print(res.round(4).to_string(), flush=True)
print(f"\nFinal set: {len(final_cols)} features. Added: {sorted(chosen)}", flush=True)
