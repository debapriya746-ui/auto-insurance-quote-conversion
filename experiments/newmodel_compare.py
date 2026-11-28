"""Paired fold-level comparison of new-model candidates vs the baseline.

Acceptance rule (fixed BEFORE seeing results):
  STANDALONE: mean paired fold diff (cand - baseline) > 1 SD of those 15 diffs.
  BLEND:      Spearman corr with baseline < 0.90 AND the fixed 50/50 rank-average
              (cand, baseline) beats baseline by > 1 SD of its paired fold diffs.
Blend weight is NOT tuned for the decision; a weight grid is printed for info only
(it is optimistic because it is chosen on the same OOF).
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

from experiments import newmodel_common as nc


def fold_aucs(y, oof, fl):
    return np.array([roc_auc_score(y[va], oof[r, va]) for r, f, tr, va in fl])


def rank_blend(a, b, w=0.5):
    return np.vstack([w * rankdata(a[k]) / len(a[k]) + (1 - w) * rankdata(b[k]) / len(b[k]) for k in range(len(a))])


def verdict(diffs):
    m, s = diffs.mean(), diffs.std(ddof=1)
    return m, s, m > s


def main(names):
    D = nc.load()
    y = D["y"]
    fl = nc.folds(y)
    base = nc.load_oof("baseline")
    b_f = fold_aucs(y, base, fl)
    print(f"baseline           fold AUC {b_f.mean():.4f} +/- {b_f.std(ddof=1):.4f}   "
          f"pooled OOF {np.mean([roc_auc_score(y, base[k]) for k in range(nc.N_REPEATS)]):.4f}")
    for n in names:
        c = nc.load_oof(n)
        c_f = fold_aucs(y, c, fl)
        m, s, ok = verdict(c_f - b_f)
        rho = np.mean([spearmanr(c[k], base[k]).statistic for k in range(nc.N_REPEATS)])
        bl = rank_blend(c, base)
        bl_f = fold_aucs(y, bl, fl)
        bm, bs, bok = verdict(bl_f - b_f)
        print(f"\n{n:18s} fold AUC {c_f.mean():.4f} +/- {c_f.std(ddof=1):.4f}   "
              f"pooled OOF {np.mean([roc_auc_score(y, c[k]) for k in range(nc.N_REPEATS)]):.4f}")
        print(f"  standalone vs base: diff {m:+.4f} (SD {s:.4f}, wins {int((c_f > b_f).sum())}/15)  -> "
              f"{'PASS' if ok else 'fail'}")
        print(f"  spearman w/ base: {rho:.3f}")
        print(f"  50/50 rank blend: {bl_f.mean():.4f}  diff {bm:+.4f} (SD {bs:.4f}, wins {int((bl_f > b_f).sum())}/15)"
              f"  -> {'PASS' if (bok and rho < 0.90) else 'fail'}")
        grid = {w: fold_aucs(y, rank_blend(c, base, w), fl).mean() for w in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]}
        print("  (info only) weight grid on cand: " + "  ".join(f"{w}:{v:.4f}" for w, v in grid.items()))


if __name__ == "__main__":
    main(sys.argv[1:] or ["rowlevel_mean", "rowlevel_max", "ebm"])
