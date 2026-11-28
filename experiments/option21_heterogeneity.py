"""Option 21: within-policy HETEROGENEITY features, ablated vs the stable-32 baseline.

Grouped importance (option20) says the top driver-level signals are HIGH_EDU_IND
(#1) and DRIVER_AGE (top-7). Heterogeneity = within-household variation on exactly
those: a mixed-education household, a wide age gap, etc. Build these from the raw
driver/vehicle tables and test (CatBoost 5-fold OOF, mean +/- SD) whether adding
them to the stable-32 set beats it (0.7017). Also report each new feature's
grouped-permutation importance so we keep only ones that earn their place.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _heterogeneity(policy, drivers, vehicles):
    pid = policy["POLICY_ID"]
    dg = drivers.groupby("POLICY_ID")
    vg = vehicles.groupby("POLICY_ID")

    def rng(g, col):
        return (g[col].max() - g[col].min())

    def cv(g, col):
        m = g[col].mean(); s = g[col].std()
        return (s / m.replace(0, np.nan))

    out = pd.DataFrame({"POLICY_ID": pid})
    edu_mean = dg["HIGH_EDU_IND"].mean()
    out = out.merge(pd.DataFrame({
        "HET_AGE_RANGE": rng(dg, "DRIVER_AGE"),
        "HET_AGE_CV": cv(dg, "DRIVER_AGE"),
        "HET_EDU_MIXED": ((edu_mean > 0) & (edu_mean < 1)).astype(float),
        "HET_EDU_RANGE": rng(dg, "HIGH_EDU_IND"),
        "HET_ACCFREE_RANGE": rng(dg, "ACCIDENT_FREE_YRS"),
        "HET_ACCFREE_CV": cv(dg, "ACCIDENT_FREE_YRS"),
        "HET_SAFETYSCORE_RANGE": rng(dg, "SAFETY_SCORE_ADJ"),
        "HET_VEH_SAFETY_RANGE": rng(vg, "SAFETY_FEATURE_SCORE"),
        "HET_VEH_AGE_RANGE": rng(vg, "VEHICLE_AGE"),
        "HET_VEH_MILEAGE_CV": cv(vg, "ANNUAL_MILEAGE"),
    }), left_on="POLICY_ID", right_index=True, how="left")
    return out.drop(columns="POLICY_ID").reset_index(drop=True)


def _build(policy, drivers, vehicles):
    base = xgb._build_features(policy, drivers, vehicles).reset_index(drop=True)[STABLE]
    het = _heterogeneity(policy, drivers, vehicles)
    return pd.concat([base, het], axis=1), het.columns.tolist()


def _oof(X, y, cat, cols, label):
    oof = np.zeros(len(y)); sub = X[cols]; subcat = [c for c in cat if c in cols]
    fold_aucs = []
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        m = CatBoostClassifier(cat_features=subcat, iterations=450, loss_function="Logloss",
                               eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(sub.iloc[ti], y.iloc[ti], cat_features=subcat))
        p = m.predict_proba(Pool(sub.iloc[vi], cat_features=subcat))[:, 1]
        oof[vi] = p; fold_aucs.append(roc_auc_score(y.iloc[vi], p))
    print(f"{label:<30} OOF {roc_auc_score(y, oof):.4f}  fold {np.mean(fold_aucs):.4f} +/- {np.std(fold_aucs):.4f}", flush=True)
    return roc_auc_score(y, oof)


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)

    Xtr, het_cols = _build(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    Xva, _ = _build(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    X = pd.concat([Xtr, Xva], ignore_index=True)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for c in cat:
        X[c] = X[c].astype("object").where(X[c].notna(), "__MISSING__").astype(str)
    print(f"Heterogeneity features added: {het_cols}", flush=True)

    # ablation: stable-32 vs stable-32 + heterogeneity
    base = _oof(X, y, cat, STABLE, "stable-32 (baseline)")
    full = _oof(X, y, cat, STABLE + het_cols, "stable-32 + heterogeneity")
    print(f"\nAUC delta: {full - base:+.4f}", flush=True)

    # per-heterogeneity-feature grouped permutation importance (on full model)
    m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                           eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
    # quick single-split perm importance for the het features
    ti, vi = next(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    allcols = STABLE + het_cols
    m.fit(Pool(X[allcols].iloc[ti], y.iloc[ti], cat_features=cat))
    Xv = X[allcols].iloc[vi].reset_index(drop=True); yv = y.iloc[vi].reset_index(drop=True)
    b = roc_auc_score(yv, m.predict_proba(Pool(Xv, cat_features=cat))[:, 1])
    rng2 = np.random.default_rng(SEED)
    print("\nHeterogeneity feature permutation importance (1 fold):", flush=True)
    for c in het_cols:
        Xp = Xv.copy(); Xp[c] = Xv[c].values[rng2.permutation(len(Xv))]
        imp = b - roc_auc_score(yv, m.predict_proba(Pool(Xp, cat_features=cat))[:, 1])
        print(f"  {c:<24}{imp:+.5f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
