"""Equal-weight rank blend of CatBoost + EBM + XGBoost (precursor of the final blend).

Superseded by variable_selection/step10_blend.py, which keeps the same members on
the 16 selected features and adds a per-era CatBoost.

Chosen from the apples-to-apples CV table (all saved OOFs on the frozen 5x3 folds):
CB + EBM + XGB = 0.7050 fold AUC, +0.0064 vs CatBoost, 15/15 folds. That table used
the phase-2 XGBoost OOF, whose original script was not kept, so this rebuilds XGBoost
(tuned params, frequency-encoded ZIP, its own stable features from
per_model_stable_sets.json) and FIRST re-verifies the blend on the frozen folds with
this rebuilt XGBoost's own OOF (saved as 'xgb'). Then refits all three on every
labeled policy (5 seeds each) and writes:
  submissions/submission_catboost_solo.csv
  submissions/submission_xgboost_solo.csv
  submissions/submission_catboost_ebm_xgb_blend.csv
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from experiments import newmodel_common as nc
from experiments.option2_encoding_xgboost import TUNED, _build_pipeline
from experiments.option39_ebm import DROP, make_ebm
from models.generate_ebm_blend import CB_ITERS, SEEDS, _write
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

XGB_FEATS = json.load(open(qc.OUTPUT_DIR / "per_model_stable_sets.json"))["xgboost"]
HIGH_CARD_THRESHOLD = 20


def xgb_frames():
    r = nc.read
    X = pd.concat([xgb._build_features(r("train_policy"), r("train_drivers"), r("train_vehicles")),
                   xgb._build_features(r("valid_features"), r("valid_drivers"), r("valid_vehicles"))],
                  ignore_index=True)[XGB_FEATS]
    H = xgb._build_features(r("holdout_features"), r("holdout_drivers"), r("holdout_vehicles"))[XGB_FEATS]
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    high = [c for c in cat if X[c].nunique() > HIGH_CARD_THRESHOLD]
    return X, H, cat, high, [c for c in X.columns if c not in cat]


def xgb_model(X, cat, high, num, seed):
    m = _build_pipeline(X, high, [c for c in cat if c not in high], num, "frequency", TUNED)
    return m.set_params(xgb__random_state=seed)


def ranks(o):
    return np.vstack([rankdata(o[k]) / o.shape[1] for k in range(o.shape[0])])


def main():
    D = nc.load()
    y, fl = D["y"], nc.folds(D["y"])
    Xx, Hx, xcat, xhigh, xnum = xgb_frames()
    print(f"XGBoost: {Xx.shape[1]} own stable features, high-card {xhigh}", flush=True)

    # 1) verify: rebuilt XGB OOF on frozen folds, then the 3-model blend
    oof = np.full((nc.N_REPEATS, len(y)), np.nan)
    for r, f, tr, va in fl:
        m = xgb_model(Xx, xcat, xhigh, xnum, nc.SEED).fit(Xx.iloc[tr], y[tr])
        oof[r, va] = m.predict_proba(Xx.iloc[va])[:, 1]
    nc.save_oof("xgb", oof)
    ph = pd.read_csv(qc.OUTPUT_DIR / "phase2_oof_predictions.csv")["xgboost"].to_numpy()
    print(f"rebuilt XGB vs phase-2 XGB OOF Spearman: {pd.Series(oof[0]).corr(pd.Series(ph), method='spearman'):.3f}",
          flush=True)

    cb, ebm = nc.load_oof("baseline"), nc.load_oof("ebm")
    fa = lambda o: np.array([roc_auc_score(y[va], o[r, va]) for r, _, _, va in fl])
    base = fa(cb)
    for name, o in [("XGB solo", oof), ("CB + EBM", (ranks(cb) + ranks(ebm)) / 2),
                    ("CB + EBM + XGB", (ranks(cb) + ranks(ebm) + ranks(oof)) / 3)]:
        d = fa(o) - base
        print(f"  {name:15s} fold AUC {fa(o).mean():.4f}  vs CB {d.mean():+.4f} (SD {d.std(ddof=1):.4f}, "
              f"wins {int((d > 0).sum())}/15)", flush=True)

    # 2) final refits on all labeled data, 5 seeds each
    X, H, cat, hid = D["X"], D["H"], D["cat"], D["hold_ids"]
    p_cb = np.zeros(len(H))
    for s in SEEDS:
        m = CatBoostClassifier(cat_features=cat, iterations=CB_ITERS, loss_function="Logloss",
                               random_seed=s, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        p_cb += m.fit(Pool(X, y, cat_features=cat)).predict_proba(Pool(H, cat_features=cat))[:, 1] / len(SEEDS)
    print("  CatBoost refit done", flush=True)

    Xe, He = X.drop(columns=DROP), H.drop(columns=DROP)
    ecat = [c for c in cat if c not in DROP]
    p_ebm = np.zeros(len(H))
    for s in SEEDS:
        p_ebm += make_ebm(Xe, ecat).set_params(random_state=s).fit(Xe, y).predict_proba(He)[:, 1] / len(SEEDS)
    print("  EBM refit done", flush=True)

    p_xgb = np.zeros(len(H))
    for s in SEEDS:
        p_xgb += xgb_model(Xx, xcat, xhigh, xnum, s).fit(Xx, y).predict_proba(Hx)[:, 1] / len(SEEDS)
    print("  XGBoost refit done", flush=True)

    rk = lambda p: rankdata(p) / len(p)
    blend = (rk(p_cb) + rk(p_ebm) + rk(p_xgb)) / 3
    sp = pd.DataFrame({"CB": p_cb, "EBM": p_ebm, "XGB": p_xgb}).corr(method="spearman").round(3)
    print(f"holdout Spearman:\n{sp.to_string()}", flush=True)
    _write(hid, p_cb, "submission_catboost_solo.csv")
    _write(hid, p_xgb, "submission_xgboost_solo.csv")
    _write(hid, blend, "submission_catboost_ebm_xgb_blend.csv")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
