"""Re-test two suggested levers with DIFFERENT formulations than before.

(1) Primary driver via LIVING_STATUS: the policyholder is the oldest NON-dependent
    driver; a dependent driver (e.g. a teen) is a distinct risk signal. Earlier we
    used 'oldest = primary' (hurt); this uses household role instead.
(2) Per-state price PERCENTILE: rank of QUOTED_AMT within its state (and state x
    coverage). Earlier we used price / state-mean RATIO (hurt); a percentile is
    scale-robust. Leak-free (uses only the price distribution, not the target).

Added to stable-32; CatBoost 5-fold OOF, mean +/- SD, vs baseline 0.7017.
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


def _primary_driver(drivers, policy_ids):
    d = drivers.copy()
    ls = d["LIVING_STATUS"].astype("object").astype(str).str.lower()
    d["_dep"] = (ls == "dependent").astype(int)
    d["_sort"] = d["_dep"] * 1000 - d["DRIVER_AGE"].fillna(0)  # oldest non-dependent first
    idx = d.groupby("POLICY_ID")["_sort"].idxmin()
    prim = d.loc[idx].set_index("POLICY_ID")
    cols = ["DRIVER_AGE", "SAFETY_RATING", "HIGH_EDU_IND", "ACCIDENT_FREE_YRS", "SAFETY_SCORE_ADJ"]
    out = prim[cols].add_prefix("PRIMDRV_").reindex(policy_ids).reset_index(drop=True)
    g = d.groupby("POLICY_ID")
    out["HAS_DEPENDENT_DRIVER"] = g["_dep"].max().reindex(policy_ids).fillna(0).to_numpy()
    out["N_DEPENDENT_DRIVERS"] = g["_dep"].sum().reindex(policy_ids).fillna(0).to_numpy()
    out["PRIMDRV_GENDER"] = prim["GENDER"].astype("object").reindex(policy_ids).where(lambda s: s.notna(), "__MISSING__").astype(str).to_numpy()
    out["PRIMDRV_MARITAL"] = prim["MARITAL_STATUS"].astype("object").reindex(policy_ids).where(lambda s: s.notna(), "__MISSING__").astype(str).to_numpy()
    return out


def _price_pct(pol):
    out = pd.DataFrame(index=range(len(pol)))
    out["PRICE_PCT_STATE"] = pol.groupby("STATE_CD")["QUOTED_AMT"].rank(pct=True).to_numpy()
    out["PRICE_PCT_STATE_COV"] = pol.groupby(["STATE_CD", "COV_PKG_TYPE"])["QUOTED_AMT"].rank(pct=True).to_numpy()
    return out


def _build(pol, d, v, which):
    base = xgb._build_features(pol, d, v).reset_index(drop=True)[STABLE]
    adds = []
    if "prim" in which:
        adds.append(_primary_driver(d, pol["POLICY_ID"]))
    if "price" in which:
        adds.append(_price_pct(pol))
    return pd.concat([base] + adds, axis=1) if adds else base


def _oof(X, y, label):
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    sub = X.copy()
    for c in cat:
        sub[c] = sub[c].astype("object").where(sub[c].notna(), "__MISSING__").astype(str)
    oof = np.zeros(len(y)); fa = []
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(sub, y):
        m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                               eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(sub.iloc[ti], y.iloc[ti], cat_features=cat))
        p = m.predict_proba(Pool(sub.iloc[vi], cat_features=cat))[:, 1]
        oof[vi] = p; fa.append(roc_auc_score(y.iloc[vi], p))
    print(f"{label:<30}{len(X.columns):>4} feats  OOF {roc_auc_score(y, oof):.4f}  fold {np.mean(fa):.4f} +/- {np.std(fa):.4f}", flush=True)


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    trd, trv = _read("train_drivers"), _read("train_vehicles")
    vad, vav = _read("valid_drivers"), _read("valid_vehicles")

    for name, which in [("baseline stable-32", []), ("+ primary-driver (LIVING_STATUS)", ["prim"]),
                        ("+ per-state price pctile", ["price"]), ("+ both", ["prim", "price"])]:
        X = pd.concat([_build(tr_pol, trd, trv, which), _build(va_pol, vad, vav, which)], ignore_index=True)
        _oof(X, y, name)
    print("\n(baseline to beat: 0.7017)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
