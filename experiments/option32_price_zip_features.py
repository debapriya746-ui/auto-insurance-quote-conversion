"""New price/ZIP features: ZIP3 (coarse region) and price percentile within ZIP3.

Full ZIP overfit (too sparse); ZIP3 = first 3 digits = a region, far less sparse,
may generalize. Also test price rank within ZIP3 and within a fine peer group
(state x coverage x vehicle-count bucket). Added to the simple_plus 38-feature set;
CatBoost 5-fold OOF, mean +/- SD, vs baseline ~0.7024.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.option30_retest_primary_state import _primary_driver
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]
DROP = ["DRIVER_DRIVER_AGE_MONTHS_mean", "DRIVER_DRIVER_AGE_MONTHS_std", "VEHICLE_DEPRECIATION_FACTOR_max"]
FEATS = [c for c in STABLE if c not in DROP]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _zip3(pol):
    z = pd.to_numeric(pol["ZIP_CD"], errors="coerce")
    return (z // 100).astype("Int64").astype("string").fillna("__MISSING__").astype(str).to_numpy()


def _extra(pol, which):
    out = pd.DataFrame(index=range(len(pol)))
    z3 = _zip3(pol)
    q = pd.to_numeric(pol["QUOTED_AMT"], errors="coerce")
    if "zip3" in which:
        out["ZIP3"] = z3
    if "pzip3" in which:
        out["PRICE_PCT_ZIP3"] = q.groupby(pd.Series(z3)).rank(pct=True).to_numpy()
    if "peer" in which:
        veh_bucket = pd.cut(pol["TOTAL_NUM_VEH"].fillna(0), bins=[-1, 1, 2, 3, 99], labels=False)
        key = pol["STATE_CD"].astype(str) + "|" + pol["COV_PKG_TYPE"].astype(str) + "|" + veh_bucket.astype(str)
        out["PRICE_PCT_PEER"] = q.groupby(key).rank(pct=True).to_numpy()
    return out


def _build(pol, d, v, which):
    base = xgb._build_features(pol, d, v).reset_index(drop=True)[FEATS]
    prim = _primary_driver(d, pol["POLICY_ID"])
    parts = [base, prim]
    if which:
        parts.append(_extra(pol, which))
    return pd.concat(parts, axis=1)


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
    print(f"{label:<34}{len(X.columns):>4}f  OOF {roc_auc_score(y, oof):.4f}  fold {np.mean(fa):.4f} +/- {np.std(fa):.4f}", flush=True)


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    trd, trv = _read("train_drivers"), _read("train_vehicles")
    vad, vav = _read("valid_drivers"), _read("valid_vehicles")

    for name, which in [("baseline (simple_plus 38)", []), ("+ ZIP3 (region)", ["zip3"]),
                        ("+ price pctile in ZIP3", ["pzip3"]), ("+ price pctile in peer group", ["peer"]),
                        ("+ ZIP3 + both price pctiles", ["zip3", "pzip3", "peer"])]:
        X = pd.concat([_build(tr_pol, trd, trv, which), _build(va_pol, vad, vav, which)], ignore_index=True)
        _oof(X, y, name)
    print("\n(baseline to beat ~0.7024)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
