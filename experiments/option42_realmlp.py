"""Option 42: RealMLP (pytabkit RealMLP-TD) as a 4th, structurally different blend member.

Differs from option13's plain MLP: numeric PLR embeddings, robust scaling + smooth
clipping, tuned training recipe (lr schedule, label smoothing, param-specific lrs).
Leak/overfit safeguards (fixed before running):
  - early stopping on val_fraction=0.2 carved from the TRAINING fold only (n_cv=1);
    the scored fold is never seen. Stopping metric = AUC ('1-auc_ovr') instead of the
    default class error (useless at 11% positives) - the ONLY non-default setting.
  - all preprocessing inside the fold: numeric NaN -> training-fold median + missing
    indicator; RealMLP fits its own scalers/encoders on the training fold.
  - raw ZIP_CD dropped (1,169 levels; memorization risk), ZIP3 kept - same rule as EBM.
PASS rule: CB+EBM+XGB+RealMLP equal-weight rank blend beats the saved CB+EBM+XGB blend
on the frozen folds by > 1 SD of paired diffs. Saves OOF as 'realmlp'.

CPU budget (smoke test: 222s for 4k rows): `python option42_realmlp.py gate` fits only
r0/f0 and stops unless AUC >= 0.68 (CatBoost 0.710 on that fold); `... r0` then runs
the 5 folds of repeat 0 and applies the pass rule over those 5 folds.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from pytabkit import RealMLP_TD_Classifier
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from experiments import newmodel_common as nc
from experiments.option39_ebm import DROP

MLP_PARAMS = dict(device="cpu", n_cv=1, val_fraction=0.2, val_metric_name="1-auc_ovr", verbosity=0)


def prep(Xtr, Xte, cat):
    """Fold-local preprocessing: categoricals -> category dtype (train levels), numerics -> train median + NaN flag."""
    A, B = Xtr.copy(), Xte.copy()
    for c in cat:
        lv = pd.Index(sorted(A[c].astype(str).unique()))
        A[c] = pd.Categorical(A[c].astype(str), categories=lv)
        B[c] = pd.Categorical(B[c].astype(str).where(B[c].astype(str).isin(lv), lv[0]), categories=lv)
    for c in [c for c in A.columns if c not in cat]:
        A[c] = pd.to_numeric(A[c], errors="coerce").astype(float)
        B[c] = pd.to_numeric(B[c], errors="coerce").astype(float)
        if A[c].isna().any():
            A[f"{c}__na"], B[f"{c}__na"] = A[c].isna().astype(float), B[c].isna().astype(float)
        med = A[c].median()
        A[c], B[c] = A[c].fillna(med), B[c].fillna(med)
    return A, B


def fit_predict(Xtr, ytr, Xte, cat, seed):
    A, B = prep(Xtr, Xte, cat)
    m = RealMLP_TD_Classifier(random_state=seed, **MLP_PARAMS)
    m.fit(A, ytr)
    return m.predict_proba(B)[:, 1]


def rk(v):
    return rankdata(v) / len(v)


def main():
    D = nc.load()
    X, y = D["X"].drop(columns=DROP), D["y"]
    cat = [c for c in D["cat"] if c not in DROP]
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    fl = nc.folds(y)
    if mode == "gate":
        fl = fl[:1]
    elif mode == "r0":
        fl = [t for t in fl if t[0] == 0]
    reps = sorted({t[0] for t in fl})
    print(f"RealMLP [{mode}]: {X.shape[1]} features ({len(cat)} categorical), params {MLP_PARAMS}", flush=True)

    oof = np.full((nc.N_REPEATS, len(y)), np.nan)
    for r, f, tr, va in fl:
        t0 = time.time()
        oof[r, va] = fit_predict(X.iloc[tr], y[tr], X.iloc[va], cat, nc.SEED)
        print(f"  r{r} f{f}: AUC {roc_auc_score(y[va], oof[r, va]):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    if mode == "gate":
        a = roc_auc_score(y[fl[0][3]], oof[0, fl[0][3]])
        print(f"GATE {'PASS' if a >= 0.68 else 'FAIL'} (AUC {a:.4f}, threshold 0.68)", flush=True)
        return
    nc.save_oof("realmlp", oof)

    cb, eb, xg = nc.load_oof("baseline"), nc.load_oof("ebm"), nc.load_oof("xgb")
    fa = lambda o: np.array([roc_auc_score(y[va], o[r, va]) for r, _, _, va in fl])
    b3 = np.full_like(oof, np.nan); b4 = np.full_like(oof, np.nan)
    for k in reps:
        b3[k] = rk(cb[k]) + rk(eb[k]) + rk(xg[k])
        b4[k] = rk(cb[k]) + rk(eb[k]) + rk(xg[k]) + rk(oof[k])
    for name, o in [("RealMLP solo", oof), ("CB alone", cb), ("3-blend", b3), ("4-blend (+RealMLP)", b4)]:
        print(f"{name:20s} fold AUC {fa(o).mean():.4f}", flush=True)
    d = fa(b4) - fa(b3)
    print(f"4-blend - 3-blend: {d.mean():+.4f} (SD {d.std(ddof=1):.4f}, wins {(d > 0).sum()}/{len(d)})  -> "
          f"{'PASS' if d.mean() > d.std(ddof=1) else 'fail'}", flush=True)
    sp = pd.DataFrame({"CB": cb[0], "EBM": eb[0], "XGB": xg[0], "MLP": oof[0]}).corr(method="spearman").round(3)
    print(f"Spearman (repeat 0):\n{sp.to_string()}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
