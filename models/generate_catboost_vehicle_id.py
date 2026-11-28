"""Best model + vehicle identity (full MAKE_MODEL), testing a teammate's lead.

Adds the primary vehicle's full MAKE_MODEL and the policy's modal MAKE_MODEL as
CatBoost categoricals (CatBoost ordered-encodes them, leak-free). Our CV said
MAKE_MODEL doesn't help, but the holdout may differ (a teammate reached 0.72496
with vehicle identity). Single CatBoost, refit on train+valid.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

from experiments.option30_retest_primary_state import _primary_driver
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]
OUT = qc.ROOT / "submissions" / "submission_catboost_vehicle_id.csv"


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _z3(p):
    z = pd.to_numeric(p["ZIP_CD"], errors="coerce")
    return (z // 100).astype("Int64").astype("string").fillna("__MISSING__").astype(str).to_numpy()


def _mode(s):
    m = s.dropna().mode()
    return m.iloc[0] if len(m) else np.nan


def _vehicle_id(policy, vehicles):
    prim = vehicles[vehicles["CAR_NO"].eq(1)].set_index("POLICY_ID")["MAKE_MODEL"]
    mode = vehicles.groupby("POLICY_ID")["MAKE_MODEL"].agg(_mode)
    out = pd.DataFrame(index=range(len(policy)))
    out["PRIMARY_MAKE_MODEL"] = policy["POLICY_ID"].map(prim).astype("string").fillna("__MISSING__").astype(str).to_numpy()
    out["MAKE_MODEL_MODE"] = policy["POLICY_ID"].map(mode).astype("string").fillna("__MISSING__").astype(str).to_numpy()
    return out


def _build(p, d, v, edges):
    b = xgb._build_features(p, d, v).reset_index(drop=True)[STABLE]
    e = pd.DataFrame(index=range(len(p)))
    e["ZIP3"] = _z3(p)
    q = pd.to_numeric(p["QUOTED_AMT"], errors="coerce")
    e["PRICE_BIN5"] = pd.cut(q, bins=edges, labels=["q1", "q2", "q3", "q4", "q5"], include_lowest=True).astype("object").astype(str).to_numpy()
    return pd.concat([b, _primary_driver(d, p["POLICY_ID"]), e, _vehicle_id(p, v)], axis=1)


def _prep(frame, cat):
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o


def main():
    tp, vp, hp = _read("train_policy"), _read("valid_features"), _read("holdout_features")
    ytr = tp.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    yva = vt.reindex(vp["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([ytr, yva], ignore_index=True)
    aq = pd.concat([pd.to_numeric(tp["QUOTED_AMT"], errors="coerce"), pd.to_numeric(vp["QUOTED_AMT"], errors="coerce")], ignore_index=True)
    edges = list(aq.quantile([0, .2, .4, .6, .8, 1.0]).to_numpy()); edges[0], edges[-1] = -np.inf, np.inf

    X = pd.concat([_build(tp, _read("train_drivers"), _read("train_vehicles"), edges),
                   _build(vp, _read("valid_drivers"), _read("valid_vehicles"), edges)], ignore_index=True)
    holdout = _build(hp, _read("holdout_drivers"), _read("holdout_vehicles"), edges)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    Xp, Hp = _prep(X, cat), _prep(holdout, cat)
    print(f"Vehicle-identity model: {X.shape[1]} features ({len(cat)} categorical, incl. MAKE_MODEL)", flush=True)

    i_tr, i_es = train_test_split(np.arange(len(y)), test_size=0.15, random_state=SEED, stratify=y)
    m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss", eval_metric="AUC",
                           random_seed=SEED, verbose=False, thread_count=-1, od_type="Iter", od_wait=150, **CATBOOST_TUNED)
    m.fit(Pool(Xp.iloc[i_tr], y.iloc[i_tr], cat_features=cat),
          eval_set=Pool(Xp.iloc[i_es], y.iloc[i_es], cat_features=cat), use_best_model=True)
    print(f"best_iteration: {m.best_iteration_}", flush=True)
    proba = m.predict_proba(Pool(Hp, cat_features=cat))[:, 1]

    sub = pd.DataFrame({"POLICY_ID": hp["POLICY_ID"].reset_index(drop=True), "CONVERT_IND_PRED": proba})
    tmpl = pd.read_csv(qc.ROOT / "sample_submission.csv").columns.tolist()
    assert sub.columns.tolist() == tmpl and not sub["POLICY_ID"].duplicated().any()
    assert len(sub) == len(hp) and np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
    sub.to_csv(OUT, index=False, float_format="%.10f")
    print(f"Saved {len(sub):,} -> {OUT}  mean={proba.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
