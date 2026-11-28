"""Final safeguard: re-score the chosen CB + EBM + XGB blend on 15 FRESH folds.

Every decision so far was made on the frozen folds (seed 2026). This re-runs all three
members on RepeatedStratifiedKFold 5x3 with seed 2027 - a split no decision ever saw -
to confirm the blend's gain over CatBoost isn't specific to the original partition.
"""

from __future__ import annotations

import numpy as np
from catboost import Pool
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from experiments import newmodel_common as nc
from experiments.option39_ebm import DROP, make_ebm
from experiments.option41_year_price_features import fit_cb
from models.generate_three_model_blend import xgb_frames, xgb_model

SEED_FRESH = 2027


def main():
    D = nc.load()
    X, y, cat = D["X"], D["y"], D["cat"]
    Xe, ecat = X.drop(columns=DROP), [c for c in cat if c not in DROP]
    Xx, _, xcat, xhigh, xnum = xgb_frames()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED_FRESH)
    d_blend, d_cbebm, a_cb, a_bl = [], [], [], []
    for k, (tr, va) in enumerate(rskf.split(np.zeros(len(y)), y)):
        pc = fit_cb(X, y, cat, tr, k % 5).predict_proba(Pool(X.iloc[va], cat_features=cat))[:, 1]
        pe = make_ebm(Xe, ecat).fit(Xe.iloc[tr], y[tr]).predict_proba(Xe.iloc[va])[:, 1]
        px = xgb_model(Xx, xcat, xhigh, xnum, nc.SEED).fit(Xx.iloc[tr], y[tr]).predict_proba(Xx.iloc[va])[:, 1]
        r = lambda v: rankdata(v) / len(v)
        acb = roc_auc_score(y[va], pc)
        abl = roc_auc_score(y[va], r(pc) + r(pe) + r(px))
        a2 = roc_auc_score(y[va], r(pc) + r(pe))
        a_cb.append(acb); a_bl.append(abl); d_blend.append(abl - acb); d_cbebm.append(a2 - acb)
        print(f"  fold {k:2d}: CB {acb:.4f}  CB+EBM {a2:.4f}  CB+EBM+XGB {abl:.4f}", flush=True)
    d, d2 = np.array(d_blend), np.array(d_cbebm)
    print(f"\nFRESH folds (seed {SEED_FRESH}): CB {np.mean(a_cb):.4f} | 3-blend {np.mean(a_bl):.4f}")
    print(f"  CB+EBM     vs CB: {d2.mean():+.4f} (SD {d2.std(ddof=1):.4f}, wins {(d2 > 0).sum()}/15)")
    print(f"  CB+EBM+XGB vs CB: {d.mean():+.4f} (SD {d.std(ddof=1):.4f}, wins {(d > 0).sum()}/15)  "
          f"[original folds: +0.0061, 15/15]")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
