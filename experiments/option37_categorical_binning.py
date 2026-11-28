"""Categorical binning: coarser ZIP (ZIP2), rare-MAKE consolidation, STATE->region.

ZIP3 helped a lot; test a multi-resolution ZIP (add ZIP2 super-region), consolidating
rare vehicle makes into 'other', and grouping the 8 states into regions. Each added
to the 43-feature best set; CatBoost 5-fold OOF vs base ~0.7052.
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
REGION = {"NY": "NE", "NJ": "NE", "CT": "NE", "MN": "MW", "WI": "MW", "AL": "S", "FL": "S", "GA": "S"}


def rd(k):
    return pd.read_csv(qc.FILES[k], dtype={"POLICY_ID": "string"})


def z(p, n):
    zc = pd.to_numeric(p["ZIP_CD"], errors="coerce")
    div = 100 if n == 3 else 1000
    return (zc // div).astype("Int64").astype("string").fillna("__MISSING__").astype(str).to_numpy()


def _base(p, d, v, edges):
    b = xgb._build_features(p, d, v).reset_index(drop=True)[STABLE]
    e = pd.DataFrame(index=range(len(p)))
    e["ZIP3"] = z(p, 3)
    q = pd.to_numeric(p["QUOTED_AMT"], errors="coerce")
    e["PRICE_BIN5"] = pd.cut(q, bins=edges, labels=["q1", "q2", "q3", "q4", "q5"], include_lowest=True).astype("object").astype(str).to_numpy()
    return pd.concat([b, _primary_driver(d, p["POLICY_ID"]), e], axis=1), b


def _oof(X, y, label):
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    sub = X.copy()
    for c in cat:
        sub[c] = sub[c].astype("object").where(sub[c].notna(), "__MISSING__").astype(str)
    o = np.zeros(len(y)); fa = []
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(sub, y):
        m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss", eval_metric="AUC",
                               random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(sub.iloc[ti], y.iloc[ti], cat_features=cat))
        o[vi] = m.predict_proba(Pool(sub.iloc[vi], cat_features=cat))[:, 1]; fa.append(roc_auc_score(y.iloc[vi], o[vi]))
    print(f"{label:<28}{len(X.columns):>4}f  OOF {roc_auc_score(y, o):.4f}  fold {np.mean(fa):.4f} +/- {np.std(fa):.4f}", flush=True)


def main():
    tp, vp = rd("train_policy"), rd("valid_features")
    ytr = tp.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    yva = vt.reindex(vp["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([ytr, yva], ignore_index=True)
    aq = pd.concat([pd.to_numeric(tp["QUOTED_AMT"], errors="coerce"), pd.to_numeric(vp["QUOTED_AMT"], errors="coerce")], ignore_index=True)
    edges = list(aq.quantile([0, .2, .4, .6, .8, 1.0]).to_numpy()); edges[0], edges[-1] = -np.inf, np.inf

    bt, _ = _base(tp, rd("train_drivers"), rd("train_vehicles"), edges)
    bv, _ = _base(vp, rd("valid_drivers"), rd("valid_vehicles"), edges)
    base = pd.concat([bt, bv], ignore_index=True)
    zip2 = np.concatenate([z(tp, 2), z(vp, 2)])
    region = np.concatenate([pd.Series(tp["STATE_CD"]).map(REGION).fillna("other").to_numpy(),
                             pd.Series(vp["STATE_CD"]).map(REGION).fillna("other").to_numpy()])
    # rare-make consolidation on PRIMARY_VEHICLE_MAKE
    mk = base["PRIMARY_VEHICLE_MAKE"].astype(str)
    vc = mk.value_counts(); rare = set(vc[vc < 50].index)
    mk_grp = mk.where(~mk.isin(rare), "other").to_numpy()

    _oof(base, y, "best base (43f)")
    b1 = base.copy(); b1["ZIP2"] = zip2
    _oof(b1, y, "+ ZIP2 (super-region)")
    b2 = base.copy(); b2["MAKE_GRP"] = mk_grp
    _oof(b2, y, "+ rare-make consolidated")
    b3 = base.copy(); b3["STATE_REGION"] = region
    _oof(b3, y, "+ state region")
    b4 = base.copy(); b4["ZIP2"] = zip2; b4["MAKE_GRP"] = mk_grp
    _oof(b4, y, "+ ZIP2 + make-grp")
    print("\n(base to beat ~0.7052)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
