"""Explainability on the FINAL 16-feature model: CatBoost SHAP + era-split PDP + EBM shape functions."""
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parents[2]
from variable_selection.vs_common import CB_PARAMS, SEED, cats_in, load_features

TAB = ROOT / "deck" / "tables"; TAB.mkdir(parents=True, exist_ok=True)

X, y, H, lab, hp = load_features()
X = X.reset_index(drop=True)
KEPT = pd.read_csv(ROOT / "variable_selection/outputs/step6_chosen_features.csv").feature.tolist()
X["LOG_PRICE_PRE2017"] = X.LOG_QUOTED_AMT.where(X.ERA_2017 == 0)
X["LOG_PRICE_POST2017"] = X.LOG_QUOTED_AMT.where(X.ERA_2017 == 1)
X["EDU_PRE2017"] = X.EDU_SHARE.where(X.ERA_2017 == 0)
X["EDU_POST2017"] = X.EDU_SHARE.where(X.ERA_2017 == 1)
FEATS = KEPT + ["LOG_PRICE_PRE2017", "LOG_PRICE_POST2017", "EDU_PRE2017", "EDU_POST2017"]
CAT = cats_in(FEATS)
Xf = X[FEATS]
print(f"{len(FEATS)} features, {len(CAT)} categorical", flush=True)

# ---------------- CatBoost SHAP on the full labeled set ----------------
m = CatBoostClassifier(cat_features=CAT, **CB_PARAMS).fit(Pool(Xf, y, cat_features=CAT))
sv = m.get_feature_importance(Pool(Xf, y, cat_features=CAT), type="ShapValues")[:, :-1]
np.save(TAB / "shap_values_final.npy", sv)
Xf.to_parquet(TAB / "shap_X_final.parquet") if hasattr(Xf, "to_parquet") else None

imp = pd.DataFrame({"feature": FEATS, "mean_abs_shap": np.abs(sv).mean(0)})
# signed direction: Spearman between feature value and its SHAP (numeric only)
dirs = []
for i, c in enumerate(FEATS):
    if c in CAT:
        dirs.append(np.nan)
    else:
        v = pd.to_numeric(Xf[c], errors="coerce")
        ok = v.notna().to_numpy()
        dirs.append(pd.Series(v[ok]).corr(pd.Series(sv[ok, i]), method="spearman"))
imp["value_shap_corr"] = dirs
imp = imp.sort_values("mean_abs_shap", ascending=False)
imp.to_csv(TAB / "shap_importance_final.csv", index=False)
print(imp.round(4).to_string(index=False), flush=True)

# ---------------- era-split PDP for price and education ----------------
def pdp(col, grid, era):
    """Average predicted probability as col sweeps the grid, holding the era fixed."""
    s = (X.ERA_2017 == era).to_numpy()
    base = Xf.loc[s].copy()
    out = []
    for v in grid:
        t = base.copy()
        t[col] = v
        if col == "LOG_QUOTED_AMT":
            t["LOG_PRICE_PRE2017"] = v if era == 0 else np.nan
            t["LOG_PRICE_POST2017"] = v if era == 1 else np.nan
            t["PRICE_PER_VEHICLE"] = np.exp(v) / t["VEH_ROWS"].clip(lower=1)
        if col == "EDU_SHARE":
            t["EDU_PRE2017"] = v if era == 0 else np.nan
            t["EDU_POST2017"] = v if era == 1 else np.nan
        out.append(m.predict_proba(Pool(t, cat_features=CAT))[:, 1].mean())
    return np.array(out)

pgrid = np.log(np.array([1500, 2000, 2500, 3000, 3500, 4000, 5000, 6000, 8000, 10000]))
egrid = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
rows = []
for era, lbl in [(0, "2015-16"), (1, "2017-18")]:
    for v, p in zip(pgrid, pdp("LOG_QUOTED_AMT", pgrid, era)):
        rows.append(dict(kind="price", era=lbl, x=float(np.exp(v)), pred=p))
    for v, p in zip(egrid, pdp("EDU_SHARE", egrid, era)):
        rows.append(dict(kind="education", era=lbl, x=float(v), pred=p))
pd.DataFrame(rows).to_csv(TAB / "pdp_era.csv", index=False)
print("\nsaved pdp_era.csv", flush=True)

# ---------------- observed conversion by price decile and era (data, not model) ----------------
q = pd.to_numeric(lab.reset_index(drop=True).QUOTED_AMT, errors="coerce")
d = pd.DataFrame({"y": y, "q": q, "era": np.where(X.ERA_2017 == 1, "2017-18", "2015-16"),
                  "edu": X.EDU_SHARE})
d["pbin"] = d.groupby("era").q.transform(lambda s: pd.qcut(s, 5, labels=False))
pg = d.groupby(["era", "pbin"]).agg(n=("y", "size"), rate=("y", "mean"), med_q=("q", "median")).reset_index()
d["ebin"] = pd.cut(d.edu, [-.01, .01, .49, .51, .99, 1.01], labels=["0", "<0.5", "0.5", ">0.5", "1"])
eg = d.groupby(["era", "ebin"], observed=True).agg(n=("y", "size"), rate=("y", "mean")).reset_index()
pg.to_csv(TAB / "observed_price_by_era.csv", index=False)
eg.to_csv(TAB / "observed_edu_by_era.csv", index=False)
print("\n=== observed conversion by price quintile and era ==="); print(pg.round(4).to_string(index=False))
print("\n=== observed conversion by education share and era ==="); print(eg.round(4).to_string(index=False))

# ---------------- EBM glassbox shape functions ----------------
from interpret.glassbox import ExplainableBoostingClassifier

types = ["nominal" if c in CAT else "continuous" for c in FEATS]
eb = ExplainableBoostingClassifier(feature_types=types, interactions=10, outer_bags=8, max_bins=256,
                                   learning_rate=0.015, min_samples_leaf=4, random_state=SEED, n_jobs=-1).fit(Xf, y)
g = eb.explain_global()
dat = g.data()
ebm_imp = pd.DataFrame({"term": dat["names"], "importance": dat["scores"]}).sort_values("importance", ascending=False)
ebm_imp.to_csv(TAB / "ebm_term_importance.csv", index=False)
print("\n=== EBM top terms ==="); print(ebm_imp.head(20).round(4).to_string(index=False), flush=True)

shapes = []
for i, name in enumerate(eb.term_names_):
    if len(eb.term_features_[i]) != 1:
        continue
    dd = g.data(i)
    if dd.get("type") == "univariate" and "names" in dd:
        xs, ys = dd["names"], dd["scores"]
        for j, sc in enumerate(ys):
            lo = xs[j] if not isinstance(xs[j], str) else xs[j]
            shapes.append(dict(term=name, x=lo, score=sc,
                               upper=dd.get("upper_bounds", [np.nan]*len(ys))[j] if dd.get("upper_bounds") is not None else np.nan,
                               lower=dd.get("lower_bounds", [np.nan]*len(ys))[j] if dd.get("lower_bounds") is not None else np.nan))
pd.DataFrame(shapes).to_csv(TAB / "ebm_shapes.csv", index=False)
print("\nsaved ebm_shapes.csv / ebm_term_importance.csv", flush=True)
