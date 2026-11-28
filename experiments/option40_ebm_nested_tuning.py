"""Option 40: nested-CV tuning of the EBM, judged by the 3-model BLEND (pre-registered).

Outer: the 5 folds of repeat 0 of the frozen harness (newmodel_common.folds).
Inner: StratifiedKFold(3) on each outer-train part picks the config by mean inner AUC
(EBM solo); the outer fold never influences the choice. Grid fixed in advance (12):
  interactions {5, 10, 20} x min_samples_leaf {4, 20} x smoothing_rounds {75, 200}
(current EBM = 10 / 4 / 75 is in the grid). interaction_smoothing_rounds = smoothing_rounds.

PASS rule (fixed before running): CB + tunedEBM + XGB equal-weight rank blend beats
CB + currentEBM + XGB on the 5 outer folds by > 1 SD of the paired diffs.
If it passes, the final config = the one selected most often across outer folds
(ties -> highest mean inner AUC), and its full 15-fold OOF is saved as 'ebm_tuned'.
"""

from __future__ import annotations

import itertools
import json
import time
from collections import Counter

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments import newmodel_common as nc
from experiments.option39_ebm import DROP, EBM_PARAMS

GRID = [dict(interactions=i, min_samples_leaf=m, smoothing_rounds=s, interaction_smoothing_rounds=s)
        for i, m, s in itertools.product([5, 10, 20], [4, 20], [75, 200])]


def ebm(X, cat, cfg, seed=nc.SEED):
    types = ["nominal" if c in cat else "continuous" for c in X.columns]
    p = {**EBM_PARAMS, **cfg, "random_state": seed}
    return ExplainableBoostingClassifier(feature_types=types, **p)


def key(cfg):
    return f"int{cfg['interactions']}_leaf{cfg['min_samples_leaf']}_sm{cfg['smoothing_rounds']}"


def rk(v):
    return rankdata(v) / len(v)


def main():
    D = nc.load()
    X, y = D["X"].drop(columns=DROP), D["y"]
    cat = [c for c in D["cat"] if c not in DROP]
    fl = nc.folds(y)
    outer = [t for t in fl if t[0] == 0]
    cb, xg, ebm_cur = nc.load_oof("baseline")[0], nc.load_oof("xgb")[0], nc.load_oof("ebm")[0]

    oof_t = np.full(len(y), np.nan)
    picks, inner_log = [], {}
    for _, f, tr, va in outer:
        t0 = time.time()
        inner = StratifiedKFold(3, shuffle=True, random_state=nc.SEED + f).split(np.zeros(len(tr)), y[tr])
        inner = list(inner)
        score = {}
        for cfg in GRID:
            a = []
            for itr, iva in inner:
                m = ebm(X, cat, cfg).fit(X.iloc[tr[itr]], y[tr[itr]])
                a.append(roc_auc_score(y[tr[iva]], m.predict_proba(X.iloc[tr[iva]])[:, 1]))
            score[key(cfg)] = float(np.mean(a))
        best = max(GRID, key=lambda c: score[key(c)])
        picks.append(key(best)); inner_log[f] = score
        m = ebm(X, cat, best).fit(X.iloc[tr], y[tr])
        oof_t[va] = m.predict_proba(X.iloc[va])[:, 1]
        cur = score[key(dict(interactions=10, min_samples_leaf=4, smoothing_rounds=75))]
        print(f"outer f{f}: picked {key(best)} (inner {score[key(best)]:.4f} vs current {cur:.4f})  "
              f"outer AUC tuned {roc_auc_score(y[va], oof_t[va]):.4f} / current {roc_auc_score(y[va], ebm_cur[va]):.4f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)

    d_solo, d_blend = [], []
    for _, f, tr, va in outer:
        b_cur = rk(cb[va]) + rk(ebm_cur[va]) + rk(xg[va])
        b_tun = rk(cb[va]) + rk(oof_t[va]) + rk(xg[va])
        d_blend.append(roc_auc_score(y[va], b_tun) - roc_auc_score(y[va], b_cur))
        d_solo.append(roc_auc_score(y[va], oof_t[va]) - roc_auc_score(y[va], ebm_cur[va]))
    d_blend, d_solo = np.array(d_blend), np.array(d_solo)
    passed = d_blend.mean() > d_blend.std(ddof=1)
    print(f"\nEBM solo   tuned - current: {d_solo.mean():+.4f} (SD {d_solo.std(ddof=1):.4f}, wins {(d_solo > 0).sum()}/5)")
    print(f"3-blend    tuned - current: {d_blend.mean():+.4f} (SD {d_blend.std(ddof=1):.4f}, wins {(d_blend > 0).sum()}/5)"
          f"  -> {'PASS' if passed else 'fail'}")
    print(f"picks per outer fold: {picks}")

    mean_inner = {k: np.mean([inner_log[f][k] for f in inner_log]) for k in inner_log[0]}
    top = sorted(mean_inner.items(), key=lambda kv: -kv[1])[:5]
    print("top-5 configs by mean inner AUC: " + "  ".join(f"{k}:{v:.4f}" for k, v in top))
    cnt = Counter(picks)
    final = max(cnt, key=lambda k: (cnt[k], mean_inner[k]))
    out = {"passed": bool(passed), "picks": picks, "final_config": final if passed else "int10_leaf4_sm75",
           "blend_diff_mean": float(d_blend.mean()), "blend_diff_sd": float(d_blend.std(ddof=1)),
           "mean_inner_auc": mean_inner}
    json.dump(out, open(nc.OOF_DIR / "ebm_nested_tuning.json", "w"), indent=2)

    if passed:
        cfg = next(c for c in GRID if key(c) == final)
        full = np.full((nc.N_REPEATS, len(y)), np.nan)
        for r, f, tr, va in fl:
            full[r, va] = ebm(X, cat, cfg).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
        nc.save_oof("ebm_tuned", full)
        print(f"saved 15-fold OOF for final config {final}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
