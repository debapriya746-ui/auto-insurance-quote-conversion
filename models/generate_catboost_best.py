"""Best simple model: single CatBoost on stable-32 + primary-driver + ZIP3 + price-quintile.

CV OOF 0.7045 (vs ensemble 0.7021), ONE model. Keeps raw ZIP_CD AND ZIP3 (dropping
raw hurt). Price quintile added alongside raw price (replacing it hurt). Refit on
train+validation, early-stopped, predicts holdout.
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
OUT = qc.ROOT / "submissions" / "submission_catboost_best.csv"


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _zip3(pol):
    z = pd.to_numeric(pol["ZIP_CD"], errors="coerce")
    return (z // 100).astype("Int64").astype("string").fillna("__MISSING__").astype(str).to_numpy()


def _build(pol, d, v, edges):
    base = xgb._build_features(pol, d, v).reset_index(drop=True)[STABLE]
    extra = pd.DataFrame(index=range(len(pol)))
    extra["ZIP3"] = _zip3(pol)
    q = pd.to_numeric(pol["QUOTED_AMT"], errors="coerce")
    extra["PRICE_BIN5"] = pd.cut(q, bins=edges, labels=["q1", "q2", "q3", "q4", "q5"],
                                 include_lowest=True).astype("object").astype(str).to_numpy()
    return pd.concat([base, _primary_driver(d, pol["POLICY_ID"]), extra], axis=1)


def _prep(frame, cat):
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features"); ho_pol = _read("holdout_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)

    # quintile edges from all labeled prices, applied to holdout too
    allq = pd.concat([pd.to_numeric(tr_pol["QUOTED_AMT"], errors="coerce"),
                      pd.to_numeric(va_pol["QUOTED_AMT"], errors="coerce")], ignore_index=True)
    edges = list(allq.quantile([0, .2, .4, .6, .8, 1.0]).to_numpy())
    edges[0], edges[-1] = -np.inf, np.inf

    X = pd.concat([_build(tr_pol, _read("train_drivers"), _read("train_vehicles"), edges),
                   _build(va_pol, _read("valid_drivers"), _read("valid_vehicles"), edges)], ignore_index=True)
    holdout = _build(ho_pol, _read("holdout_drivers"), _read("holdout_vehicles"), edges)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    Xp, Hp = _prep(X, cat), _prep(holdout, cat)
    print(f"Best simple model: 1 CatBoost, {X.shape[1]} features ({len(cat)} categorical)", flush=True)

    i_tr, i_es = train_test_split(np.arange(len(y)), test_size=0.15, random_state=SEED, stratify=y)
    m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss", eval_metric="AUC",
                           random_seed=SEED, verbose=False, thread_count=-1, od_type="Iter", od_wait=150, **CATBOOST_TUNED)
    m.fit(Pool(Xp.iloc[i_tr], y.iloc[i_tr], cat_features=cat),
          eval_set=Pool(Xp.iloc[i_es], y.iloc[i_es], cat_features=cat), use_best_model=True)
    print(f"best_iteration: {m.best_iteration_}", flush=True)
    proba = m.predict_proba(Pool(Hp, cat_features=cat))[:, 1]

    sub = pd.DataFrame({"POLICY_ID": ho_pol["POLICY_ID"].reset_index(drop=True), "CONVERT_IND_PRED": proba})
    tmpl = pd.read_csv(qc.ROOT / "sample_submission.csv").columns.tolist()
    assert sub.columns.tolist() == tmpl and not sub["POLICY_ID"].duplicated().any()
    assert len(sub) == len(ho_pol) and np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
    sub.to_csv(OUT, index=False, float_format="%.10f")
    print(f"Saved {len(sub):,} -> {OUT}  mean={proba.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
