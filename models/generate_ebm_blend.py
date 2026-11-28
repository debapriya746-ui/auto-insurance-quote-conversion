"""EBM (option39) standalone + its 50/50 rank blend with the baseline CatBoost.

Chosen by newmodel_compare.py under the pre-set rule: EBM failed standalone
(-0.0034) but its fixed 50/50 rank blend with CatBoost PASSED (+0.0036 fold AUC,
13/15 folds, Spearman 0.86). Row-level (option38) failed both tests.

Both refit on all 29,496 labeled policies, 5 seeds each, probabilities averaged.
CatBoost uses a FIXED 400 iterations instead of single-split early stopping: in CV
the 15% ES split stopped anywhere from 71 to 740 iterations (median 340); 400 ~=
the median scaled for ~1.5x more training rows. Writes:
  submissions/submission_ebm.csv
  submissions/submission_catboost_ebm_blend.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata

from experiments import newmodel_common as nc
from experiments.option39_ebm import DROP, make_ebm
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc

SEEDS = [2026, 2027, 2028, 2029, 2030]
CB_ITERS = 400


def _write(ids, proba, name):
    sub = pd.DataFrame({"POLICY_ID": ids, "CONVERT_IND_PRED": proba})
    tmpl = pd.read_csv(qc.ROOT / "sample_submission.csv").columns.tolist()
    assert sub.columns.tolist() == tmpl and not sub["POLICY_ID"].duplicated().any()
    assert np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
    out = qc.ROOT / "submissions" / name
    sub.to_csv(out, index=False, float_format="%.10f")
    print(f"Saved {len(sub):,} -> {out}  mean={proba.mean():.4f}", flush=True)


def main():
    D = nc.load()
    X, H, y, cat, hid = D["X"], D["H"], D["y"], D["cat"], D["hold_ids"]

    Xe, He = X.drop(columns=DROP), H.drop(columns=DROP)
    ecat = [c for c in cat if c not in DROP]
    ebm = np.zeros(len(H))
    for s in SEEDS:
        m = make_ebm(Xe, ecat).set_params(random_state=s).fit(Xe, y)
        ebm += m.predict_proba(He)[:, 1] / len(SEEDS)
        print(f"  EBM seed {s} done", flush=True)

    cb = np.zeros(len(H))
    for s in SEEDS:
        m = CatBoostClassifier(cat_features=cat, iterations=CB_ITERS, loss_function="Logloss",
                               random_seed=s, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(X, y, cat_features=cat))
        cb += m.predict_proba(Pool(H, cat_features=cat))[:, 1] / len(SEEDS)
        print(f"  CatBoost seed {s} done", flush=True)

    blend = 0.5 * rankdata(ebm) / len(ebm) + 0.5 * rankdata(cb) / len(cb)
    print(f"holdout Spearman EBM vs CatBoost: {pd.Series(ebm).corr(pd.Series(cb), method='spearman'):.3f}", flush=True)
    _write(hid, ebm, "submission_ebm.csv")
    _write(hid, blend, "submission_catboost_ebm_blend.csv")

    prev = pd.read_csv(qc.ROOT / "submissions" / "submission_catboost_zip3_pricebin_primary.csv")
    prev = prev.set_index("POLICY_ID")["CONVERT_IND_PRED"].reindex(hid).to_numpy()
    for n, p in [("EBM", ebm), ("CatBoost-400", cb), ("blend", blend)]:
        print(f"Spearman {n} vs previous best submission (0.72002 LB): "
              f"{pd.Series(p).corr(pd.Series(prev), method='spearman'):.3f}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
