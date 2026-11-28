"""Step 5: Business and regulatory review.

1. Direction check. Fit CatBoost on all labeled data (all kept candidates) and compute
   SHAP values. For each variable and each era:
     numeric     -> Spearman correlation between the value and its SHAP effect
                    (+ rises with value, - falls, 'curved' if weak correlation but real effect);
                    also the value band with the highest average effect.
     categorical -> the levels with the highest and lowest average effect.
   Compare with the expected direction written in step 1.
2. Regulatory flag for variables that are restricted or sensitive in US personal auto.
Output: outputs/step5_business_review.csv
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import spearmanr

from variable_selection.vs_common import CANDIDATES, CB_PARAMS, OUT, REGULATED, cats_in, group_of, is_cat, load_features

X, y, H, lab, hp = load_features()
kept = pd.read_csv(OUT / "step2_kept.csv").feature.tolist()
X = X[kept]
cat = cats_in(kept)
era = X["ERA_2017"].to_numpy()
expected = {f: d for f, _, _, _, d in CANDIDATES}

m = CatBoostClassifier(cat_features=cat, **CB_PARAMS).fit(Pool(X, y, cat_features=cat))
shap = m.get_feature_importance(Pool(X, y, cat_features=cat), type="ShapValues")[:, :-1]
S = pd.DataFrame(shap, columns=kept)


def describe(f, mask):
    s, v = S.loc[mask, f], X.loc[mask, f]
    size = float(s.abs().mean())
    if is_cat(X[f]):
        lv = s.groupby(v.astype(str)).mean()
        lv = lv[v.astype(str).value_counts().reindex(lv.index) >= 100]
        return size, "levels", f"best {lv.idxmax()} ({lv.max():+.2f}); worst {lv.idxmin()} ({lv.min():+.2f})"
    ok = v.notna()
    rho = spearmanr(v[ok], s[ok]).correlation if v[ok].nunique() > 1 else np.nan
    band = pd.qcut(v[ok].rank(method="first"), 5, labels=False)
    peak = s[ok].groupby(band.to_numpy()).mean()
    edges = v[ok].groupby(band.to_numpy()).agg(["min", "max"])
    lo, hi = edges.loc[peak.idxmax()]
    shape = "+" if rho > 0.3 else "-" if rho < -0.3 else "curved"
    return size, shape, f"rho {rho:+.2f}; highest effect for values {lo:g} to {hi:g}"


rows = []
for f in kept:
    rec = {"feature": f, "group": group_of(f), "expected": expected[f]}
    for name, mask in [("2015_16", era == 0), ("2017_18", era == 1)]:
        size, shape, detail = describe(f, mask)
        rec[f"effect_size_{name}"] = round(size, 4)
        rec[f"direction_{name}"] = shape
        rec[f"detail_{name}"] = detail
    obs = {rec["direction_2015_16"], rec["direction_2017_18"]}
    if rec["expected"] == "?" or "levels" in obs:
        rec["agrees_with_hypothesis"] = "open question"
    elif obs == {rec["expected"]}:
        rec["agrees_with_hypothesis"] = "yes"
    elif rec["expected"] in obs:
        rec["agrees_with_hypothesis"] = "only in one era"
    else:
        rec["agrees_with_hypothesis"] = "no"
    rec["regulatory_flag"] = REGULATED.get(rec["group"], "")
    rows.append(rec)

res = pd.DataFrame(rows).sort_values("effect_size_2015_16", ascending=False)
res.to_csv(OUT / "step5_business_review.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(res[["feature", "expected", "direction_2015_16", "direction_2017_18", "effect_size_2015_16",
           "effect_size_2017_18", "agrees_with_hypothesis"]].to_string(index=False))
print("\nContradicts the hypothesis:")
print(res.loc[res.agrees_with_hypothesis.isin(["no", "only in one era"]),
              ["feature", "expected", "detail_2015_16", "detail_2017_18"]].to_string(index=False))
print("\nRegulated or sensitive:", res.loc[res.regulatory_flag != "", "feature"].tolist())
