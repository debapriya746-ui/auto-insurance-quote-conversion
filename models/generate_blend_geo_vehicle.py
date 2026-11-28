"""Internal diverse blend: the geo/price model + a vehicle-identity model.

Model A = the 0.72002-leaderboard model (stable + ZIP3 + price-bin + primary-driver) -- its
holdout predictions read from its submission file.
Model B = a vehicle-identity CatBoost (stable + primary-driver + full MAKE_MODEL,
primary + modal) -- NO ZIP3/price-bin, so it leans on vehicle identity instead.
Blend = rank-average(A, B). Also reports CV OOF of each + their correlation + the
blended OOF, so we see the diversity payoff on CV before trusting the holdout blend.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from experiments.option30_retest_primary_state import _primary_driver
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]
A_FILE = qc.ROOT / "submissions" / "submission_catboost_zip3_pricebin_primary.csv"
OUT = qc.ROOT / "submissions" / "submission_blend_geo_vehicle.csv"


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


# Model A features (geo/price) -- to recompute A's OOF for the correlation check
def _buildA(p, d, v, edges):
    b = xgb._build_features(p, d, v).reset_index(drop=True)[STABLE]
    e = pd.DataFrame(index=range(len(p)))
    e["ZIP3"] = _z3(p)
    q = pd.to_numeric(p["QUOTED_AMT"], errors="coerce")
    e["PRICE_BIN5"] = pd.cut(q, bins=edges, labels=["q1", "q2", "q3", "q4", "q5"], include_lowest=True).astype("object").astype(str).to_numpy()
    return pd.concat([b, _primary_driver(d, p["POLICY_ID"]), e], axis=1)


def _buildB(p, d, v):
    b = xgb._build_features(p, d, v).reset_index(drop=True)[STABLE]
    return pd.concat([b, _primary_driver(d, p["POLICY_ID"]), _vehicle_id(p, v)], axis=1)


def _prep(frame):
    cat = frame.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    o = frame.copy()
    for c in cat:
        o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
    return o, cat


def _cv_oof(X, y):
    Xp, cat = _prep(X)
    oof = np.zeros(len(y))
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xp, y):
        m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss", eval_metric="AUC",
                               random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(Xp.iloc[ti], y.iloc[ti], cat_features=cat))
        oof[vi] = m.predict_proba(Pool(Xp.iloc[vi], cat_features=cat))[:, 1]
    return oof


def _fit_predict(Xtr, ytr, Xho):
    Xp, cat = _prep(Xtr); Hp, _ = _prep(Xho)
    i_tr, i_es = train_test_split(np.arange(len(ytr)), test_size=0.15, random_state=SEED, stratify=ytr)
    m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss", eval_metric="AUC",
                           random_seed=SEED, verbose=False, thread_count=-1, od_type="Iter", od_wait=150, **CATBOOST_TUNED)
    m.fit(Pool(Xp.iloc[i_tr], ytr.iloc[i_tr], cat_features=cat),
          eval_set=Pool(Xp.iloc[i_es], ytr.iloc[i_es], cat_features=cat), use_best_model=True)
    return m.predict_proba(Pool(Hp, cat_features=cat))[:, 1]


def main():
    tp, vp, hp = _read("train_policy"), _read("valid_features"), _read("holdout_features")
    ytr = tp.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    yva = vt.reindex(vp["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([ytr, yva], ignore_index=True)
    aq = pd.concat([pd.to_numeric(tp["QUOTED_AMT"], errors="coerce"), pd.to_numeric(vp["QUOTED_AMT"], errors="coerce")], ignore_index=True)
    edges = list(aq.quantile([0, .2, .4, .6, .8, 1.0]).to_numpy()); edges[0], edges[-1] = -np.inf, np.inf
    trd, trv, vad, vav, hod, hov = (_read("train_drivers"), _read("train_vehicles"), _read("valid_drivers"),
                                    _read("valid_vehicles"), _read("holdout_drivers"), _read("holdout_vehicles"))

    # CV OOF for A and B -> diversity + blend check
    XA = pd.concat([_buildA(tp, trd, trv, edges), _buildA(vp, vad, vav, edges)], ignore_index=True)
    XB = pd.concat([_buildB(tp, trd, trv), _buildB(vp, vad, vav)], ignore_index=True)
    oA, oB = _cv_oof(XA, y), _cv_oof(XB, y)
    rA, rB = rankdata(oA) / len(oA), rankdata(oB) / len(oB)
    print(f"A (geo/price) OOF {roc_auc_score(y, oA):.4f} | B (vehicle-id) OOF {roc_auc_score(y, oB):.4f} | corr {np.corrcoef(oA, oB)[0,1]:.3f}", flush=True)
    for wb in [0.3, 0.4, 0.5]:
        print(f"  blend rank {1-wb:.1f}A/{wb:.1f}B OOF {roc_auc_score(y, (1-wb)*rA + wb*rB):.4f}", flush=True)

    # Holdout: read A's predictions from its submission, compute B, rank-average
    A = pd.read_csv(A_FILE, dtype={"POLICY_ID": "string"}).set_index("POLICY_ID")["CONVERT_IND_PRED"]
    pB = _fit_predict(XB, y, _buildB(hp, hod, hov))
    pA = A.reindex(hp["POLICY_ID"]).to_numpy()
    rankA = rankdata(pA) / len(pA); rankB = rankdata(pB) / len(pB)
    blend = 0.6 * rankA + 0.4 * rankB
    sub = pd.DataFrame({"POLICY_ID": hp["POLICY_ID"].reset_index(drop=True), "CONVERT_IND_PRED": blend})
    assert not sub["POLICY_ID"].duplicated().any() and len(sub) == len(hp) and np.isfinite(blend).all()
    sub.to_csv(OUT, index=False, float_format="%.10f")
    print(f"\nSaved blend (0.6 geo/price + 0.4 vehicle-id, rank-avg) -> {OUT}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
