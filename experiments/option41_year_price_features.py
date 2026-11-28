"""Option 41: year-aware price features, tested as ONE pre-registered block.

Motivation: EBM picked 6/10 interactions with QUOTE_YEAR (price, edu, ZIP3, price bin)
-> price sensitivity may shift by year. option30 tested price percentile within
STATE / STATE x COV but never along the year axis. Block (fixed before running,
label-free, computed over ALL policies incl. holdout so CV and final features match):
  F1 PRICE_PCT_YEAR_STATE   percentile of QUOTED_AMT within (quote year, state)
  F2 PRICE_PCT_YEAR_COV     percentile within (quote year, coverage package)
  F3 LOGPRICE_DEV_YEAR_STATE log(price) - mean log(price) in (year, state)
  F4 QUOTE_TIME_IDX         months since the first quote date (continuous trend)
No thresholds read off EBM shapes, no target-based encodings.

Each blend member gets the block added (same protocol as its saved no-feature OOF):
CatBoost (baseline ES protocol), EBM (current params), XGBoost (own 30 + block).
PASS rule: CB+EBM+XGB equal-weight rank blend WITH block beats the saved blend
WITHOUT block on the 15 frozen folds by > 1 SD of paired diffs.
Secondary (reported, not the decision): fit on the original train split only,
score the original validation split, with vs without the block.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from experiments import newmodel_common as nc
from experiments.option39_ebm import DROP, make_ebm
from models.generate_three_model_blend import xgb_frames, xgb_model
from models.generate_tuned_submissions import CATBOOST_TUNED

NEW = ["PRICE_PCT_YEAR_STATE", "PRICE_PCT_YEAR_COV", "LOGPRICE_DEV_YEAR_STATE", "QUOTE_TIME_IDX"]


def year_price_block():
    """Block for labeled rows (train then valid, same order as nc.load) and holdout."""
    tp, vp, hp = nc.read("train_policy"), nc.read("valid_features"), nc.read("holdout_features")
    A = pd.concat([tp, vp, hp], ignore_index=True)[["QUOTE_DT", "STATE_CD", "COV_PKG_TYPE", "QUOTED_AMT"]]
    dt = pd.to_datetime(A["QUOTE_DT"])
    yr = dt.dt.year
    q = pd.to_numeric(A["QUOTED_AMT"], errors="coerce")
    lq = np.log(q.clip(lower=1))
    st = A["STATE_CD"].astype("object").fillna("__MISSING__").astype(str)
    cov = A["COV_PKG_TYPE"].astype("object").fillna("__MISSING__").astype(str)
    B = pd.DataFrame({
        "PRICE_PCT_YEAR_STATE": q.groupby([yr, st]).rank(pct=True),
        "PRICE_PCT_YEAR_COV": q.groupby([yr, cov]).rank(pct=True),
        "LOGPRICE_DEV_YEAR_STATE": lq - lq.groupby([yr, st]).transform("mean"),
        "QUOTE_TIME_IDX": (yr * 12 + dt.dt.month) - (yr * 12 + dt.dt.month).min(),
    })
    n = len(tp) + len(vp)
    return B.iloc[:n].reset_index(drop=True), B.iloc[n:].reset_index(drop=True), len(tp)


def fit_cb(X, y, cat, tr, seed_f):
    i_fit, i_es = train_test_split(tr, test_size=0.15, random_state=nc.SEED + seed_f, stratify=y[tr])
    m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss", eval_metric="AUC",
                           random_seed=nc.SEED, verbose=False, thread_count=-1, od_type="Iter", od_wait=150,
                           **CATBOOST_TUNED)
    return m.fit(Pool(X.iloc[i_fit], y[i_fit], cat_features=cat),
                 eval_set=Pool(X.iloc[i_es], y[i_es], cat_features=cat), use_best_model=True)


def rk(v):
    return rankdata(v) / len(v)


def main():
    D = nc.load()
    y, cat, fl = D["y"], D["cat"], nc.folds(D["y"])
    B, _, n_tr = year_price_block()
    Xc = pd.concat([D["X"], B], axis=1)
    Xe = Xc.drop(columns=DROP)
    ecat = [c for c in cat if c not in DROP]
    Xx, _, xcat, xhigh, xnum = xgb_frames()
    Xx = pd.concat([Xx, B], axis=1)
    xnum = xnum + NEW
    print(f"block added: {NEW}\n  CB {Xc.shape[1]} feats, EBM {Xe.shape[1]}, XGB {Xx.shape[1]}", flush=True)
    print(B.describe().T[["mean", "std", "min", "max"]].round(3).to_string(), flush=True)

    oof = {k: np.full((nc.N_REPEATS, len(y)), np.nan) for k in ["cb_f", "ebm_f", "xgb_f"]}
    for r, f, tr, va in fl:
        t0 = time.time()
        oof["cb_f"][r, va] = fit_cb(Xc, y, cat, tr, f).predict_proba(Pool(Xc.iloc[va], cat_features=cat))[:, 1]
        oof["ebm_f"][r, va] = make_ebm(Xe, ecat).fit(Xe.iloc[tr], y[tr]).predict_proba(Xe.iloc[va])[:, 1]
        oof["xgb_f"][r, va] = xgb_model(Xx, xcat, xhigh, xnum, nc.SEED).fit(Xx.iloc[tr], y[tr]).predict_proba(Xx.iloc[va])[:, 1]
        print(f"  r{r} f{f} done ({time.time() - t0:.0f}s)", flush=True)
    for k, v in oof.items():
        nc.save_oof(k, v)

    old = {"cb": nc.load_oof("baseline"), "ebm": nc.load_oof("ebm"), "xgb": nc.load_oof("xgb")}
    fa = lambda o: np.array([roc_auc_score(y[va], o[r, va]) for r, _, _, va in fl])
    blend = lambda a, b, c: np.vstack([rk(a[k]) + rk(b[k]) + rk(c[k]) for k in range(nc.N_REPEATS)])
    res = {}
    for name, new, base in [("CatBoost", oof["cb_f"], old["cb"]), ("EBM", oof["ebm_f"], old["ebm"]),
                            ("XGBoost", oof["xgb_f"], old["xgb"]),
                            ("3-blend", blend(oof["cb_f"], oof["ebm_f"], oof["xgb_f"]),
                             blend(old["cb"], old["ebm"], old["xgb"]))]:
        d = fa(new) - fa(base)
        res[name] = dict(with_block=float(fa(new).mean()), without=float(fa(base).mean()),
                         diff=float(d.mean()), sd=float(d.std(ddof=1)), wins=int((d > 0).sum()))
        tag = ("  -> PASS" if d.mean() > d.std(ddof=1) else "  -> fail") if name == "3-blend" else ""
        print(f"{name:9s} with {fa(new).mean():.4f} | without {fa(base).mean():.4f} | diff {d.mean():+.4f} "
              f"(SD {d.std(ddof=1):.4f}, wins {(d > 0).sum()}/15){tag}", flush=True)

    # secondary: original train split -> original validation split
    tr, va = np.arange(n_tr), np.arange(n_tr, len(y))
    Xc0, Xe0 = D["X"], D["X"].drop(columns=DROP)
    Xx0, _, _, _, xnum0 = xgb_frames()
    sec = {}
    for label, (C, E, Xg, num) in {"without": (Xc0, Xe0, Xx0, xnum0), "with": (Xc, Xe, Xx, xnum)}.items():
        pc = fit_cb(C, y, cat, tr, 0).predict_proba(Pool(C.iloc[va], cat_features=cat))[:, 1]
        pe = make_ebm(E, ecat).fit(E.iloc[tr], y[tr]).predict_proba(E.iloc[va])[:, 1]
        px = xgb_model(Xg, xcat, xhigh, num, nc.SEED).fit(Xg.iloc[tr], y[tr]).predict_proba(Xg.iloc[va])[:, 1]
        sec[label] = float(roc_auc_score(y[va], rk(pc) + rk(pe) + rk(px)))
    print(f"secondary (train -> validation) 3-blend AUC: without {sec['without']:.4f} | with {sec['with']:.4f} "
          f"| diff {sec['with'] - sec['without']:+.4f}", flush=True)
    res["secondary_validation"] = sec
    json.dump(res, open(nc.OOF_DIR / "year_price_block_results.json", "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
