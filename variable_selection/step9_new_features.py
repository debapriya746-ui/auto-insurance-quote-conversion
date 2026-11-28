"""Step 9: Test new feature ideas on top of the 16 kept features. 10-fold stratified CV, seed 2026.

A) POLICY_ID number: alone vs noise (re-check).
B) Ideas added one family at a time to the kept 16:
   price_bin5     quoted amount in 5 quantile groups (edges from labeled data)
   time_trend     days since 2015-01-01, plus days since 2017-01-01 (0 before): a trend with a kink at 2017
   price_rel      log price minus the median log price of the same quote month (price vs the market then)
   era_split      price and education split into a pre-2017 and a post-2017 column
   policy_id      ID number as a numeric feature
Output: outputs/step9_new_features.csv
"""
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from variable_selection.vs_common import CB_PARAMS, OUT, SEED, cats_in, load_features

X, y, H, lab, hp = load_features()
KEPT = pd.read_csv(OUT / "step6_chosen_features.csv").feature.tolist()

# ---------- new features (no target used) ----------
allp = pd.concat([lab, hp], ignore_index=True)
dt = pd.to_datetime(allp.QUOTE_DT)
q = pd.to_numeric(allp.QUOTED_AMT, errors="coerce")
N = pd.DataFrame(index=allp.index)
N["POLICY_NUM"] = allp.POLICY_ID.str.extract(r"(\d+)")[0].astype(float)
N["TIME_DAYS"] = (dt - pd.Timestamp("2015-01-01")).dt.days
N["DAYS_AFTER_2017"] = (dt - pd.Timestamp("2017-01-01")).dt.days.clip(lower=0)
lq = np.log(q.clip(lower=1))
N["PRICE_REL_MONTH"] = lq - lq.groupby(dt.dt.to_period("M")).transform("median")
era = (dt.dt.year >= 2017)
N["LOG_PRICE_PRE2017"] = lq.where(~era)
N["LOG_PRICE_POST2017"] = lq.where(era)
n_lab = len(lab)
edges = np.quantile(q[:n_lab].dropna(), [0, .2, .4, .6, .8, 1]); edges[0], edges[-1] = -np.inf, np.inf
N["PRICE_BIN5"] = pd.cut(q, edges, labels=["q1", "q2", "q3", "q4", "q5"]).astype(object).fillna("MISSING").astype(str)
NL = N.iloc[:n_lab].reset_index(drop=True)
X = pd.concat([X.reset_index(drop=True), NL], axis=1)
X["EDU_PRE2017"] = X.EDU_SHARE.where(X.ERA_2017 == 0)
X["EDU_POST2017"] = X.EDU_SHARE.where(X.ERA_2017 == 1)

FAMILIES = {"price_bin5": ["PRICE_BIN5"], "time_trend": ["TIME_DAYS", "DAYS_AFTER_2017"],
            "price_rel": ["PRICE_REL_MONTH"],
            "era_split": ["LOG_PRICE_PRE2017", "LOG_PRICE_POST2017", "EDU_PRE2017", "EDU_POST2017"],
            "policy_id": ["POLICY_NUM"]}
cats = lambda f: cats_in([c for c in f if c != "PRICE_BIN5"]) + (["PRICE_BIN5"] if "PRICE_BIN5" in f else [])

skf = list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y))

# ---------- A) POLICY_ID alone vs noise ----------
def oof_auc(col, yy):
    b = pd.qcut(col, 10, labels=False, duplicates="drop")
    p = np.zeros(len(yy))
    for tr, va in skf:
        r = pd.Series(yy[tr]).groupby(b.iloc[tr].values).mean()
        p[va] = b.iloc[va].map(r).fillna(yy[tr].mean()).values
    return roc_auc_score(yy, p)
rng = np.random.default_rng(SEED)
pid = X.POLICY_NUM
print(f"POLICY_ID alone: AUC {oof_auc(pid, y):.4f}; noise (max of 10 shuffles) "
      f"{max(oof_auc(pid, rng.permutation(y)) for _ in range(10)):.4f}; "
      f"corr with date {np.corrcoef(pid, X.QUOTE_YEAR)[0, 1]:.3f}", flush=True)

# ---------- B) add each family to kept 16 ----------
SETS = {"kept_16": KEPT, **{f"+{k}": KEPT + v for k, v in FAMILIES.items()}}
rows = []
for i, (tr, va) in enumerate(skf):
    t0 = time.time()
    for name, f in SETS.items():
        c = cats(f)
        m = CatBoostClassifier(cat_features=c, **CB_PARAMS).fit(Pool(X[f].iloc[tr], y[tr], cat_features=c))
        rows.append(dict(fold=i, set=name, auc=roc_auc_score(y[va], m.predict_proba(X[f].iloc[va])[:, 1])))
    print(f"fold {i} done ({time.time() - t0:.0f}s)", flush=True)

p = pd.DataFrame(rows).pivot_table(index="fold", columns="set", values="auc")
d = p.sub(p["kept_16"], axis=0)
summ = pd.DataFrame({"mean_auc": p.mean(), "gain": d.mean(), "sd_gain": d.std(), "folds_better": (d > 0).sum()})
summ["passes_rule"] = summ.gain > summ.sd_gain
summ = summ.sort_values("mean_auc", ascending=False)
summ.to_csv(OUT / "step9_new_features.csv")
print(summ.round(4).to_string())
