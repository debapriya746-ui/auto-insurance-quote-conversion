"""Stack the three small wins: primary-driver + ZIP3 + price-quintile.

Each helped separately on CatBoost CV. Test whether they stack on the stable-32
base (kept full, since 32+primary 0.7024 > 29+primary 0.7014). Also try dropping
raw ZIP_CD in favour of ZIP3 only. Frozen 5-fold CV, mean +/- SD.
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


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _zip3(pol):
    z = pd.to_numeric(pol["ZIP_CD"], errors="coerce")
    return (z // 100).astype("Int64").astype("string").fillna("__MISSING__").astype(str).to_numpy()


def _build(pol, d, v, feats, add_zip3, add_quint, drop_zip):
    base = xgb._build_features(pol, d, v).reset_index(drop=True)[feats].copy()
    if drop_zip and "ZIP_CD" in base:
        base = base.drop(columns="ZIP_CD")
    parts = [base, _primary_driver(d, pol["POLICY_ID"])]
    extra = pd.DataFrame(index=range(len(pol)))
    if add_zip3:
        extra["ZIP3"] = _zip3(pol)
    if add_quint:
        extra["PRICE_BIN5"] = pd.qcut(pd.to_numeric(pol["QUOTED_AMT"], errors="coerce"), 5,
                                      labels=["q1", "q2", "q3", "q4", "q5"], duplicates="drop").astype("object").astype(str).to_numpy()
    if len(extra.columns):
        parts.append(extra)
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
        oof[vi] = m.predict_proba(Pool(sub.iloc[vi], cat_features=cat))[:, 1]
        fa.append(roc_auc_score(y.iloc[vi], oof[vi]))
    print(f"{label:<40}{len(X.columns):>4}f  OOF {roc_auc_score(y, oof):.4f}  fold {np.mean(fa):.4f} +/- {np.std(fa):.4f}", flush=True)


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    trd, trv = _read("train_drivers"), _read("train_vehicles")
    vad, vav = _read("valid_drivers"), _read("valid_vehicles")

    def run(label, add_zip3, add_quint, drop_zip):
        X = pd.concat([_build(tr_pol, trd, trv, STABLE, add_zip3, add_quint, drop_zip),
                       _build(va_pol, vad, vav, STABLE, add_zip3, add_quint, drop_zip)], ignore_index=True)
        _oof(X, y, label)

    run("stable32 + primary (ref)", False, False, False)
    run("+ ZIP3", True, False, False)
    run("+ ZIP3 + quintile", True, True, False)
    run("+ ZIP3 + quintile, drop raw ZIP", True, True, True)
    print("\n(ensemble reference 0.7021)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
