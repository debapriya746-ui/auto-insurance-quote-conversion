"""Deck metrics for the final 16-feature 4-model blend, from the saved 5x3 OOF predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
from variable_selection.vs_common import folds, load_features

OUT = ROOT / "deck" / "tables"; OUT.mkdir(parents=True, exist_ok=True)

M = ["cb", "cb_era", "xgb", "ebm"]
oof = {m: np.load(ROOT / "variable_selection/outputs" / f"step10_oof_{m}.npy") for m in M}
X, y, H, lab, hp = load_features()
fl = folds(y)
N, BASE = len(y), y.mean()
print(f"n={N:,}  base rate={BASE:.4%}  positives={y.sum():,}")

def rank_blend(ps):  # same recipe as step10
    return sum(rankdata(p) / len(p) for p in ps) / len(ps)

def prob_blend(ps):
    return np.mean(ps, axis=0)

def prec_at_decile(yy, s, q=0.10):
    k = int(round(len(s) * q))
    idx = np.argsort(-s)[:k]
    return yy[idx].mean(), k

# ---------- per-fold metrics (15 folds) ----------
rows = []
for r, f, tr, va in fl:
    mem = [oof[m][r, va] for m in M]
    scores = {m: oof[m][r, va] for m in M}
    scores["blend_rank"] = rank_blend(mem)
    scores["blend_prob"] = prob_blend(mem)
    for name, s in scores.items():
        p10, k = prec_at_decile(y[va], s)
        rows.append(dict(model=name, repeat=r, fold=f, n=len(va), auc=roc_auc_score(y[va], s),
                         prec_top_decile=p10, lift_top_decile=p10 / y[va].mean(), n_flagged=k))
per_fold = pd.DataFrame(rows)
per_fold.to_csv(OUT / "per_fold_metrics.csv", index=False)

summ = per_fold.groupby("model").agg(auc_mean=("auc", "mean"), auc_sd=("auc", lambda s: s.std(ddof=1)),
                                     p10_mean=("prec_top_decile", "mean"),
                                     p10_sd=("prec_top_decile", lambda s: s.std(ddof=1)),
                                     lift_mean=("lift_top_decile", "mean")).round(4)
summ["auc_se"] = (per_fold.groupby("model").auc.std(ddof=1) / np.sqrt(15)).round(4)
summ = summ.loc[M + ["blend_rank", "blend_prob"]]
print("\n=== per-fold mean over 5x3 = 15 folds ===")
print(summ.to_string())
summ.to_csv(OUT / "model_summary.csv")

# paired test: blend vs best single member
piv = per_fold.pivot_table(index=["repeat", "fold"], columns="model", values="auc")
for a, b in [("blend_rank", "cb"), ("blend_rank", "blend_prob")]:
    d = piv[a] - piv[b]
    print(f"paired {a} vs {b}: diff {d.mean():+.5f}  sd {d.std(ddof=1):.5f}  wins {(d>0).sum()}/15")

# ---------- pooled OOF score for deciles / calibration (repeat 0, rank within fold) ----------
score_rank = np.full(N, np.nan); score_prob = np.full(N, np.nan)
for r, f, tr, va in fl:
    if r != 0: continue
    mem = [oof[m][r, va] for m in M]
    score_rank[va] = rank_blend(mem); score_prob[va] = prob_blend(mem)
assert not np.isnan(score_rank).any()
pooled_auc_rank = roc_auc_score(y, score_rank); pooled_auc_prob = roc_auc_score(y, score_prob)
p10r, k = prec_at_decile(y, score_rank); p10p, _ = prec_at_decile(y, score_prob)
print(f"\npooled repeat-0 OOF: AUC rank {pooled_auc_rank:.4f} / prob {pooled_auc_prob:.4f}; "
      f"P@10% rank {p10r:.4f} (lift {p10r/BASE:.2f}x) prob {p10p:.4f}; flagged {k}")
print(f"Brier (prob blend) {brier_score_loss(y, score_prob):.5f}")

# ---------- decile table ----------
def decile_table(s, pred_prob):
    d = pd.DataFrame({"y": y, "s": s, "p": pred_prob})
    d["decile"] = 10 - pd.qcut(d.s.rank(method="first"), 10, labels=False)  # 1 = highest score
    g = d.groupby("decile").agg(quotes=("y", "size"), converters=("y", "sum"),
                                observed=("y", "mean"), predicted=("p", "mean")).reset_index()
    g["lift"] = g.observed / BASE
    g = g.sort_values("decile")
    g["cum_converters"] = g.converters.cumsum()
    g["cum_capture"] = g.cum_converters / y.sum()
    g["cum_quotes_pct"] = g.quotes.cumsum() / N
    g["cum_precision"] = g.cum_converters / g.quotes.cumsum()
    return g

dec = decile_table(score_rank, score_prob)
dec.to_csv(OUT / "decile_table.csv", index=False)
print("\n=== decile table (1 = highest predicted) ===")
print(dec.round(4).to_string(index=False))

# ---------- calibration: 10 equal-count bins of predicted probability ----------
cal = pd.DataFrame({"y": y, "p": score_prob})
cal["bin"] = pd.qcut(cal.p, 10, labels=False)
cg = cal.groupby("bin").agg(n=("y", "size"), pred=("p", "mean"), obs=("y", "mean")).reset_index()
def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z*z/n
    c = (p + z*z/(2*n))/den; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return c - h, c + h
lo, hi = zip(*[wilson(r.obs*r.n, r.n) for r in cg.itertuples()])
cg["lo"], cg["hi"] = lo, hi
cg.to_csv(OUT / "calibration_table.csv", index=False)
print("\n=== calibration (10 equal-count bins of predicted probability) ===")
print(cg.round(4).to_string(index=False))

# ---------- ROC curve points ----------
fpr, tpr, _ = roc_curve(y, score_rank)
pd.DataFrame({"fpr": fpr, "tpr": tpr}).iloc[::20].to_csv(OUT / "roc_curve.csv", index=False)
np.save(ROOT / "deck/tables/score_rank_repeat0.npy", score_rank)
np.save(ROOT / "deck/tables/score_prob_repeat0.npy", score_prob)

json.dump(dict(n_labeled=int(N), positives=int(y.sum()), base_rate=float(BASE),
               auc_mean=float(summ.loc["blend_rank", "auc_mean"]), auc_sd=float(summ.loc["blend_rank", "auc_sd"]),
               auc_se=float(summ.loc["blend_rank", "auc_se"]),
               p10_mean=float(summ.loc["blend_rank", "p10_mean"]), p10_sd=float(summ.loc["blend_rank", "p10_sd"]),
               lift_top_decile=float(summ.loc["blend_rank", "lift_mean"]),
               pooled_auc=float(pooled_auc_rank), pooled_p10=float(p10r),
               brier=float(brier_score_loss(y, score_prob))),
          open(ROOT / "deck/tables/headline_metrics.json", "w"), indent=2)
print("\nsaved -> deck/tables/")
