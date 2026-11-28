"""CB + EBM + XGB equal-weight rank blend WITH the teammate's vehicle-mix block (option43).

CV said the block is a tie (-0.0004, 5/15), so this is a leaderboard PROBE: the
teammate's make-model features lost in our CV yet gained on the LB once, so the LB
may see holdout signal our CV misses. Identical to generate_three_model_blend.py
(fixed 400-iter CatBoost, near-default EBM, tuned XGB, 5 seeds each, refit on all
labeled data) except every member also gets the 26 vehicle-mix features.
Writes submissions/submission_catboost_ebm_xgb_vehiclemix.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata

from experiments import newmodel_common as nc
from experiments.option39_ebm import DROP, make_ebm
from experiments.option43_vehicle_mix_features import build_block
from models.generate_ebm_blend import CB_ITERS, SEEDS, _write
from models.generate_three_model_blend import xgb_frames, xgb_model
from models.generate_tuned_submissions import CATBOOST_TUNED


def main():
    D = nc.load()
    y, cat, hid = D["y"], D["cat"], D["hold_ids"]
    B, Bh = build_block(D)
    X, H = pd.concat([D["X"], B], axis=1), pd.concat([D["H"], Bh], axis=1)
    assert list(X.columns) == list(H.columns)
    Xx, Hx, xcat, xhigh, xnum = xgb_frames()
    Xx, Hx, xnum = pd.concat([Xx, B], axis=1), pd.concat([Hx, Bh], axis=1), xnum + B.columns.tolist()
    print(f"vehicle-mix block {B.shape[1]} feats -> CB {X.shape[1]}, XGB {Xx.shape[1]}", flush=True)

    p_cb = np.zeros(len(H))
    for s in SEEDS:
        m = CatBoostClassifier(cat_features=cat, iterations=CB_ITERS, loss_function="Logloss",
                               random_seed=s, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        p_cb += m.fit(Pool(X, y, cat_features=cat)).predict_proba(Pool(H, cat_features=cat))[:, 1] / len(SEEDS)
    print("  CatBoost done", flush=True)

    Xe, He = X.drop(columns=DROP), H.drop(columns=DROP)
    ecat = [c for c in cat if c not in DROP]
    p_ebm = np.zeros(len(H))
    for s in SEEDS:
        p_ebm += make_ebm(Xe, ecat).set_params(random_state=s).fit(Xe, y).predict_proba(He)[:, 1] / len(SEEDS)
    print("  EBM done", flush=True)

    p_xgb = np.zeros(len(H))
    for s in SEEDS:
        p_xgb += xgb_model(Xx, xcat, xhigh, xnum, s).fit(Xx, y).predict_proba(Hx)[:, 1] / len(SEEDS)
    print("  XGBoost done", flush=True)

    rk = lambda p: rankdata(p) / len(p)
    blend = (rk(p_cb) + rk(p_ebm) + rk(p_xgb)) / 3
    _write(hid, blend, "submission_catboost_ebm_xgb_vehiclemix.csv")

    prev = pd.read_csv(nc.qc.ROOT / "submissions" / "submission_catboost_ebm_xgb_blend.csv")
    prev = prev.set_index("POLICY_ID")["CONVERT_IND_PRED"].reindex(hid).to_numpy()
    print(f"Spearman vs current blend (0.72301 LB): {pd.Series(blend).corr(pd.Series(prev), method='spearman'):.3f}",
          flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
