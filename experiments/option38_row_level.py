"""Option 38: driver x vehicle ROW-LEVEL CatBoost (multi-instance), aggregated to policy.

Every earlier model aggregates drivers/vehicles (mean/min/max/std) first, then models
the policy - which discards cross-table interactions (e.g. a young driver in a
policy holding an old, low-safety car). Here each policy is expanded to the full
driver x vehicle cross-product (there is no explicit driver<->vehicle link, so all
pairs), each row = raw driver attrs + raw vehicle attrs + the policy's full
baseline feature set, labeled with the policy's target. Rows are weighted
1/n_pairs so every policy carries total weight 1. Policy score = mean of row
logits (decided a priori); max-logit is saved too, as a secondary variant.

Folds are the frozen policy-level folds (newmodel_common), mapped to rows, so no
policy straddles train/valid. Inner early-stopping split is also by policy.

NO target statistics: CatBoost's ordered TS on categoricals leaks each policy's
label through its ~7 duplicated sibling rows (v1 run: early-stopped at ~20 iters,
OOF 0.643). So every categorical (all <=130 levels) is one-hot (one_hot_max_size),
and raw ZIP_CD (1,169 levels) is replaced by its policy-level frequency.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from experiments import newmodel_common as nc
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import train_xgboost as xgb


def build_pairs(policy_ids, drivers, vehicles, X):
    """Cross-product rows. Returns (row frame, row->policy index, cat columns)."""
    pidx = pd.Series(np.arange(len(policy_ids)), index=policy_ids)
    d = drivers.copy()
    d["POLICY_ID"] = d["POLICY_ID"].astype(str)
    d["D_AGE_RANK"] = d.groupby("POLICY_ID")["DRIVER_AGE"].rank(method="first", ascending=False)
    d = d[["POLICY_ID", "D_AGE_RANK"] + xgb.DRIVER_NUMERIC + xgb.DRIVER_CATEGORICAL]
    d = d.rename(columns={c: f"D_{c}" for c in xgb.DRIVER_NUMERIC + xgb.DRIVER_CATEGORICAL})

    v = vehicles.copy()
    v["POLICY_ID"] = v["POLICY_ID"].astype(str)
    v["MAKE"] = v["MAKE_MODEL"].fillna("").astype(str).str.split(":", n=1).str[0].str.strip().replace("", np.nan)
    v = v[["POLICY_ID", "CAR_NO"] + xgb.VEHICLE_NUMERIC + xgb.VEHICLE_CATEGORICAL]
    v = v.rename(columns={c: f"V_{c}" for c in ["CAR_NO"] + xgb.VEHICLE_NUMERIC + xgb.VEHICLE_CATEGORICAL})

    rows = d.merge(v, on="POLICY_ID", how="inner")
    rows["_p"] = rows["POLICY_ID"].map(pidx).to_numpy()
    if rows["_p"].isna().any():
        raise ValueError("pair rows reference unknown policies")
    rows = rows.sort_values("_p", kind="stable").reset_index(drop=True)
    p = rows["_p"].astype(int).to_numpy()
    if np.setdiff1d(np.arange(len(policy_ids)), p).size:
        raise ValueError("some policies have no driver x vehicle rows")

    # within-pair contrast features (cheap, explicit cross-table signal)
    rows["DV_AGE_MINUS_VEH_AGE"] = rows["D_DRIVER_AGE"] - rows["V_VEHICLE_AGE"]
    rows["DV_SAFETY_X_VSAFETY"] = rows["D_SAFETY_RATING"] * rows["V_SAFETY_FEATURE_SCORE"]

    row_feats = rows.drop(columns=["POLICY_ID", "_p"]).reset_index(drop=True)
    X = X.copy()
    X["ZIP_CD"] = X["ZIP_CD"].map(X["ZIP_CD"].value_counts()).astype(float)  # policy-level frequency
    pol_feats = X.iloc[p].reset_index(drop=True)
    R = pd.concat([pol_feats, row_feats], axis=1)
    rcat = [f"D_{c}" for c in xgb.DRIVER_CATEGORICAL] + [f"V_{c}" for c in xgb.VEHICLE_CATEGORICAL]
    for c in rcat:
        R[c] = R[c].astype("object").where(R[c].notna(), "__MISSING__").astype(str)
    cat = [c for c in X.select_dtypes(include=["object", "string", "category"]).columns] + rcat
    return R, p, cat


def aggregate(raw, p, n):
    """Row logits -> policy mean-logit and max-logit."""
    s = pd.Series(raw).groupby(p)
    mean, mx = np.full(n, np.nan), np.full(n, np.nan)
    mean[s.mean().index] = s.mean().to_numpy()
    mx[s.max().index] = s.max().to_numpy()
    return mean, mx


def main():
    D = nc.load()
    X, y, ids = D["X"], D["y"], D["ids"]
    R, p, cat = build_pairs(ids, D["drivers"], D["vehicles"], X)
    w = 1.0 / np.bincount(p)[p]
    yr = y[p]
    print(f"row-level: {len(y):,} policies -> {len(R):,} pair rows ({len(R) / len(y):.2f}/policy), "
          f"{R.shape[1]} features ({len(cat)} categorical)", flush=True)

    rows_of = pd.Series(np.arange(len(p))).groupby(p).apply(lambda s: s.to_numpy()).to_dict()
    take = lambda pol: np.concatenate([rows_of[i] for i in pol])

    oof_mean = np.full((nc.N_REPEATS, len(y)), np.nan)
    oof_max = np.full((nc.N_REPEATS, len(y)), np.nan)
    iters = []
    for r, f, tr, va in nc.folds(y):
        t0 = time.time()
        p_fit, p_es = train_test_split(tr, test_size=0.15, random_state=nc.SEED + f, stratify=y[tr])
        r_fit, r_es, r_va = take(p_fit), take(p_es), take(va)
        m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss", eval_metric="AUC",
                               random_seed=nc.SEED, verbose=False, thread_count=-1, od_type="Iter", od_wait=150,
                               one_hot_max_size=255, **CATBOOST_TUNED)
        m.fit(Pool(R.iloc[r_fit], yr[r_fit], cat_features=cat, weight=w[r_fit]),
              eval_set=Pool(R.iloc[r_es], yr[r_es], cat_features=cat, weight=w[r_es]), use_best_model=True)
        raw = m.predict(Pool(R.iloc[r_va], cat_features=cat), prediction_type="RawFormulaVal")
        mean, mx = aggregate(raw, p[r_va], len(y))
        oof_mean[r, va], oof_max[r, va] = mean[va], mx[va]
        iters.append(int(m.best_iteration_))
        print(f"  r{r} f{f}: AUC mean-logit {roc_auc_score(y[va], mean[va]):.4f}  max-logit "
              f"{roc_auc_score(y[va], mx[va]):.4f}  iters {m.best_iteration_}  ({time.time() - t0:.0f}s)", flush=True)

    nc.save_oof("rowlevel_mean", oof_mean)
    nc.save_oof("rowlevel_max", oof_max)
    for name, o in [("mean-logit", oof_mean), ("max-logit", oof_max)]:
        per = [roc_auc_score(y, o[k]) for k in range(nc.N_REPEATS)]
        print(f"row-level {name} OOF AUC per repeat: {np.round(per, 4).tolist()}  mean {np.mean(per):.4f}", flush=True)
    json.dump({"best_iterations": iters}, open(nc.OOF_DIR / "newmodel_rowlevel_iters.json", "w"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
