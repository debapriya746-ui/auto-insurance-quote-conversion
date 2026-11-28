"""Investigate the synthetic data-generating structure for recoverable signal.

Three probes:
  1. Exact/near-exact relationships among numeric features (derived variables,
     |corr| > 0.99) - reveals how features were constructed.
  2. Premium recoverability: how deterministically is QUOTED_AMT a function of the
     other features? (CatBoost R^2 on log price.) If near 1.0, price is a formula
     and the residual = a clean 'markup' feature; if ~0.75, price has an
     irreducible component (likely the unobserved competitiveness that caps AUC).
  3. Noise ceiling: among near-duplicate feature vectors, how consistent is the
     target? High disagreement => conversion is partly random given features =>
     a hard AUC ceiling everyone hits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import train_test_split

from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def main():
    tr_pol = _read("train_policy")
    X = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    y = tr_pol["CONVERT_IND"].astype(int).reset_index(drop=True)

    # 1. near-exact numeric relationships
    num = X.select_dtypes(include="number")
    corr = num.corr().abs()
    print("=== Near-exact numeric relationships (|corr| > 0.98, excluding self) ===")
    seen = set()
    for a in corr.columns:
        for b in corr.columns:
            if a < b and corr.loc[a, b] > 0.98 and (a, b) not in seen:
                seen.add((a, b)); print(f"  {a}  ~  {b}   corr={corr.loc[a,b]:.4f}")
    if not seen:
        print("  none")

    # 2. premium recoverability
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    Xp = X.drop(columns=[c for c in ["QUOTED_AMT"] if c in X]).copy()
    for c in cat:
        Xp[c] = Xp[c].astype("object").where(Xp[c].notna(), "__MISSING__").astype(str)
    logp = np.log1p(tr_pol["QUOTED_AMT"].to_numpy())
    mask = np.isfinite(logp)
    i_tr, i_te = train_test_split(np.where(mask)[0], test_size=0.2, random_state=SEED)
    reg = CatBoostRegressor(iterations=1500, learning_rate=0.03, depth=8, loss_function="RMSE",
                            random_seed=SEED, verbose=False, thread_count=-1)
    reg.fit(Pool(Xp.iloc[i_tr], logp[i_tr], cat_features=cat),
            eval_set=Pool(Xp.iloc[i_te], logp[i_te], cat_features=cat), use_best_model=True)
    pred = reg.predict(Pool(Xp.iloc[i_te], cat_features=cat))
    ss_res = np.sum((logp[i_te] - pred) ** 2); ss_tot = np.sum((logp[i_te] - logp[i_te].mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    print("\n=== Premium recoverability ===")
    print(f"  CatBoost R^2 predicting log(QUOTED_AMT) from other features: {r2:.4f}")
    print("  ~1.0 => price is a deterministic formula; ~0.75 => irreducible (unobserved) component.")

    # 3. noise ceiling via near-duplicate feature vectors on top signal columns
    key_cols = ["QUOTED_AMT", "CREDIT_SCORE", "CAT_ZONE", "STATE_CD", "PRIOR_CARRIER_GRP",
                "COV_PKG_TYPE", "DISCOUNT_IND"]
    key_cols = [c for c in key_cols if c in X.columns]
    kb = X[key_cols].copy()
    if "QUOTED_AMT" in kb: kb["QUOTED_AMT"] = (kb["QUOTED_AMT"] / 500).round()
    if "CREDIT_SCORE" in kb: kb["CREDIT_SCORE"] = (kb["CREDIT_SCORE"] / 20).round()
    kb["_y"] = y.values
    g = kb.groupby(key_cols)
    sizes = g.size()
    multi = sizes[sizes >= 3].index
    if len(multi):
        sub = kb.set_index(key_cols).loc[multi]
        grp_mean = sub.groupby(level=list(range(len(key_cols))))["_y"].mean()
        grp_n = sub.groupby(level=list(range(len(key_cols))))["_y"].size()
        # how much target variance is explained by these coarse groups
        overall = y.mean()
        between = np.sum(grp_n * (grp_mean - overall) ** 2)
        total = np.sum((y.values - overall) ** 2)
        print(f"\n=== Noise ceiling (coarse near-duplicate groups on {len(key_cols)} key fields) ===")
        print(f"  groups with >=3 rows: {len(multi)}; rows covered: {int(grp_n.sum())}")
        print(f"  between-group target variance share: {between/total:.3f}  (higher => features determine conversion more)")
    print("\nDONE")


if __name__ == "__main__":
    main()
