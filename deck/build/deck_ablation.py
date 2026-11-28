"""Feature-engineering ablation on the frozen 5x3 folds. One model family (CatBoost,
fixed params) so every rung differs only in which columns it sees."""
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
from variable_selection.vs_common import CB_PARAMS, OUT, cats_in, folds, load_features

TAB = ROOT / "deck" / "tables"

X, y, H, lab, hp = load_features()
X = X.reset_index(drop=True)
X["LOG_PRICE_PRE2017"] = X.LOG_QUOTED_AMT.where(X.ERA_2017 == 0)
X["LOG_PRICE_POST2017"] = X.LOG_QUOTED_AMT.where(X.ERA_2017 == 1)
X["EDU_PRE2017"] = X.EDU_SHARE.where(X.ERA_2017 == 0)
X["EDU_POST2017"] = X.EDU_SHARE.where(X.ERA_2017 == 1)
KEPT = pd.read_csv(OUT / "step6_chosen_features.csv").feature.tolist()

A0 = ["LOG_QUOTED_AMT", "CREDIT_SCORE", "CAT_ZONE", "NUM_DRIVERS", "TOTAL_NUM_VEH",
      "DISCOUNT_IND", "HOME_POLICY_IND", "COV_PKG_TYPE", "STATE_CD", "PRIMARY_PARKING",
      "QUOTE_CHANNEL", "PRIOR_CARRIER_GRP", "PRIOR_CLAIMS_CNT", "MULTI_QUOTE_IND",
      "DAYS_TO_FOLLOWUP", "QUOTE_YEAR"]
A1 = A0 + ["AGE_MEAN", "AGE_MIN", "AGE_MAX", "EDU_SHARE"]
A2 = A1 + ["VEH_ROWS", "DRIVER_X_VEH_ROWS_GROUP", "PRICE_PER_VEHICLE"]
A3 = KEPT
A4 = KEPT + ["LOG_PRICE_PRE2017", "LOG_PRICE_POST2017", "EDU_PRE2017", "EDU_POST2017"]
LADDER = [("A0 policy table as given", A0), ("A1 + driver-table rollups", A1),
          ("A2 + listed-vehicle exposure", A2), ("A3 trim to chosen 16", A3),
          ("A4 + era-masked price and education", A4)]

fl = list(folds(y))
rows = []
for name, cols in LADDER:
    cat = cats_in(cols)
    for r, f, tr, va in fl:
        m = CatBoostClassifier(cat_features=cat, **CB_PARAMS).fit(
            Pool(X.loc[tr, cols], y[tr], cat_features=cat), verbose=False)
        pr = m.predict_proba(Pool(X.loc[va, cols], cat_features=cat))[:, 1]
        k = int(round(len(va) * 0.10))
        p10 = y[va][np.argsort(-pr)[:k]].mean()
        rows.append(dict(rung=name, n_cols=len(cols), repeat=r, fold=f,
                         auc=roc_auc_score(y[va], pr), p10=p10, lift=p10 / y[va].mean()))
    d = pd.DataFrame(rows).query("rung == @name")
    print(f"{name:40s} cols={len(cols):3d}  AUC {d.auc.mean():.4f}  sd {d.auc.std(ddof=1):.4f}", flush=True)

ab = pd.DataFrame(rows)
blend = pd.read_csv(TAB / "per_fold_metrics.csv").query("model == 'blend_rank'")
ab = pd.concat([ab, blend.assign(rung="A5 4-model blend", n_cols=20)[
    ["rung", "n_cols", "repeat", "fold", "auc"]].assign(
    p10=blend.prec_top_decile.to_numpy(), lift=blend.lift_top_decile.to_numpy())], ignore_index=True)
ab.to_csv(TAB / "ablation_by_fold.csv", index=False)

piv = ab.pivot_table(index=["repeat", "fold"], columns="rung", values="auc")
order = [n for n, _ in LADDER] + ["A5 4-model blend"]
summ = []
for i, name in enumerate(order):
    g = piv[name]
    row = dict(rung=name, n_cols=int(ab[ab.rung == name].n_cols.iloc[0]),
               auc=g.mean(), sd=g.std(ddof=1))
    if i:
        dd = g - piv[order[i - 1]]
        row.update(gain=dd.mean(), sd_gain=dd.std(ddof=1), wins=int((dd > 0).sum()),
                   passes=bool(dd.mean() > dd.std(ddof=1)))
    summ.append(row)
summ = pd.DataFrame(summ)
summ["cum_gain"] = summ.auc - summ.auc.iloc[0]
summ.to_csv(TAB / "ablation_summary.csv", index=False)
print("\n=== ablation ladder, paired on the same 15 folds ===")
print(summ.round(4).to_string(index=False))
