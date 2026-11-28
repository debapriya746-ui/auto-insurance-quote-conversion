"""Option 22: two follow-ups - a heterogeneity subset and POLICY_ID batch structure.

(a) the all-10 heterogeneity set hurt (-0.0005), but 2-3 features had faint
positive single-fold importance. Test just that subset with 5-fold mean+/-SD
(protocol: a gain must be positive AND consistent).
(b) does POLICY_ID encode batch/temporal structure? Parse the numeric id, check
univariate AUC and whether adding it to stable-32 helps OOF. Long shot.

Baseline stable-32: pooled OOF 0.7017, fold 0.7019 +/- 0.0054.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.option21_heterogeneity import _heterogeneity
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]
HET_SUBSET = ["HET_VEH_SAFETY_RANGE", "HET_AGE_CV", "HET_SAFETYSCORE_RANGE"]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _oof(X, y, cols, label):
    cat = [c for c in X.columns if c in X.select_dtypes(include=["object", "string", "category"]).columns and c in cols]
    sub = X[cols].copy()
    for c in cat:
        sub[c] = sub[c].astype("object").where(sub[c].notna(), "__MISSING__").astype(str)
    oof = np.zeros(len(y)); fa = []
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(sub, y):
        m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                               eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(sub.iloc[ti], y.iloc[ti], cat_features=cat))
        p = m.predict_proba(Pool(sub.iloc[vi], cat_features=cat))[:, 1]
        oof[vi] = p; fa.append(roc_auc_score(y.iloc[vi], p))
    print(f"{label:<34} OOF {roc_auc_score(y, oof):.4f}  fold {np.mean(fa):.4f} +/- {np.std(fa):.4f}", flush=True)
    return roc_auc_score(y, oof)


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)

    def build(pol, d, v):
        base = xgb._build_features(pol, d, v).reset_index(drop=True)[STABLE]
        het = _heterogeneity(pol, d, v)[HET_SUBSET]
        pid_num = pol["POLICY_ID"].str.replace("policy_", "", regex=False)
        pid_num = pd.to_numeric(pid_num, errors="coerce").to_numpy()
        base = base.copy(); base["_POLID_NUM"] = pid_num
        return pd.concat([base, het], axis=1)

    Xtr = build(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    Xva = build(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    X = pd.concat([Xtr, Xva], ignore_index=True)

    # #4 POLICY_ID univariate structure
    pid = X["_POLID_NUM"]; m = pid.notna()
    au = roc_auc_score(y[m], pid[m]); au = max(au, 1 - au)
    print(f"\n#4 POLICY_ID numeric univariate AUC: {au:.4f}", flush=True)
    dec = pd.qcut(pid, 10, labels=False, duplicates="drop")
    rates = pd.Series(y.values, index=dec.values).groupby(level=0).mean()
    print(f"   conversion by ID-decile spread: {rates.max()-rates.min():.4f}", flush=True)

    base = _oof(X, y, STABLE, "stable-32 (baseline)")
    print("\n#2 heterogeneity subset:", flush=True)
    _oof(X, y, STABLE + HET_SUBSET, "stable-32 + het-subset(3)")
    print("\n#4 POLICY_ID feature:", flush=True)
    _oof(X, y, STABLE + ["_POLID_NUM"], "stable-32 + POLICY_ID_num")
    print("\n#2+#4 combined:", flush=True)
    _oof(X, y, STABLE + HET_SUBSET + ["_POLID_NUM"], "stable-32 + het-subset + POLID")
    print(f"\n(baseline to beat: {base:.4f})", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
