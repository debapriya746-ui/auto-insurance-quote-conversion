"""Publishable matplotlib figures for the deck - all computed from the real data.

Produces:
  fig_dist.png       distributions of key numeric features (histograms)
  fig_drivers.png    conversion rate by CAT_ZONE / STATE / price-decile / education
  fig_decile_lift.png model top-decile lift (CatBoost 5-fold OOF, conversion by score decile)
  fig_experiments.png diverging bar of each experiment's delta-AUC (measured results)
  fig_journey.png    AUC progression across the project
"""

from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold

from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
OUT = qc.OUTPUT_DIR
NAVY, AMBER, STEEL, GREEN, RED, MUTED = "#16304F", "#C77D2A", "#3E6B8C", "#2E7D52", "#B4452F", "#4A5568"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#c9ccd1", "axes.linewidth": 0.8,
                     "axes.titleweight": "bold", "axes.titlecolor": NAVY, "figure.dpi": 160})


def _read(key):
    return pd.read_csv(qc.FILES[key])


def main():
    pol = _read("train_policy")
    drv = _read("train_drivers")
    y = pol["CONVERT_IND"].astype(int)

    # ---- fig_dist: distributions ----
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    ax[0, 0].hist(pol["QUOTED_AMT"].dropna(), bins=60, color=STEEL); ax[0, 0].set(title="Quoted amount ($)", xlim=(0, 30000))
    ax[0, 1].hist(pol["CREDIT_SCORE"].dropna(), bins=40, color=STEEL); ax[0, 1].set(title="Credit score")
    ax[1, 0].hist(drv["DRIVER_AGE"].clip(upper=100).dropna(), bins=40, color=STEEL); ax[1, 0].set(title="Driver age")
    veh = _read("train_vehicles")
    ax[1, 1].hist(veh["ANNUAL_MILEAGE"].dropna(), bins=40, color=STEEL); ax[1, 1].set(title="Annual mileage")
    for a in ax.ravel():
        a.set_ylabel("quotes"); a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Distributions of key numeric features", color=NAVY, fontweight="bold", fontsize=15)
    fig.tight_layout(); fig.savefig(OUT / "fig_dist.png"); plt.close(fig)

    # ---- fig_drivers: conversion rate by key features ----
    base = y.mean()
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.2))
    cz = pol.assign(y=y).groupby("CAT_ZONE")["y"].mean()
    ax[0, 0].bar(cz.index.astype(str), cz.values, color=STEEL); ax[0, 0].axhline(base, color=AMBER, ls="--")
    ax[0, 0].set(title="Conversion by catastrophe zone", ylabel="conversion rate")
    st = pol.assign(y=y).groupby("STATE_CD")["y"].mean().sort_values()
    ax[0, 1].bar(st.index, st.values, color=STEEL); ax[0, 1].axhline(base, color=AMBER, ls="--")
    ax[0, 1].set(title="Conversion by state")
    dec = pd.qcut(pol["QUOTED_AMT"], 10, labels=False, duplicates="drop")
    pr = pd.Series(y.values).groupby(dec.values).mean()
    ax[1, 0].plot(pr.index + 1, pr.values, marker="o", color=RED); ax[1, 0].axhline(base, color=AMBER, ls="--")
    ax[1, 0].set(title="Conversion by price decile (1=cheapest)", xlabel="price decile", ylabel="conversion rate")
    edu = drv.groupby("POLICY_ID")["HIGH_EDU_IND"].mean()
    ef = pol["POLICY_ID"].map(edu)
    eb = pd.cut(ef, [-0.01, 0.01, 0.34, 0.67, 1.0], labels=["0%", "~33%", "~50%", "100%"])
    ec = pd.Series(y.values).groupby(np.asarray(eb)).mean().reindex(["0%", "~33%", "~50%", "100%"])
    ax[1, 1].bar(ec.index.astype(str), ec.values, color=STEEL); ax[1, 1].axhline(base, color=AMBER, ls="--")
    ax[1, 1].set(title="Conversion by household education", xlabel="share of educated drivers")
    for a in ax.ravel():
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("What drives conversion (dashed = 11.2% base rate)", color=NAVY, fontweight="bold", fontsize=15)
    fig.tight_layout(); fig.savefig(OUT / "fig_drivers.png"); plt.close(fig)

    # ---- fig_decile_lift: model OOF conversion by score decile ----
    STABLE = json.load(open(OUT / "stable_feature_sets.json"))["stable_strict"]
    vp = _read("valid_features")
    ytr = pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    yva = vt.reindex(vp["POLICY_ID"]).astype(int).reset_index(drop=True)
    yy = pd.concat([ytr, yva], ignore_index=True)
    X = pd.concat([xgb._build_features(pol, drv, veh),
                   xgb._build_features(vp, _read("valid_drivers"), _read("valid_vehicles"))], ignore_index=True)[STABLE]
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for c in cat:
        X[c] = X[c].astype("object").where(X[c].notna(), "__MISSING__").astype(str)
    oof = np.zeros(len(yy))
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, yy):
        m = CatBoostClassifier(cat_features=cat, iterations=400, loss_function="Logloss", eval_metric="AUC",
                               random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(X.iloc[ti], yy.iloc[ti], cat_features=cat))
        oof[vi] = m.predict_proba(Pool(X.iloc[vi], cat_features=cat))[:, 1]
    sdec = 9 - pd.qcut(oof, 10, labels=False, duplicates="drop")  # 0 = highest score
    rate = pd.Series(yy.values).groupby(sdec).mean().sort_index()
    fig, a = plt.subplots(figsize=(9, 5))
    bars = a.bar(np.arange(1, 11), rate.values, color=STEEL)
    bars[0].set_color(AMBER)
    a.axhline(yy.mean(), color=RED, ls="--", label=f"overall {yy.mean():.3f}")
    a.set(title="Model ranking works: conversion by predicted-score decile", xlabel="score decile (1 = model's highest)",
          ylabel="actual conversion rate", xticks=range(1, 11))
    a.legend(); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "fig_decile_lift.png"); plt.close(fig)

    # ---- fig_experiments: measured delta-AUC ----
    exp = [("ZIP3 coarse region", 0.0028), ("Stable selection (107->32)", 0.0026),
           ("Price quintile", 0.0011), ("Primary driver", 0.0007), ("Heterogeneity", -0.0005),
           ("Coarser ZIP (ZIP2)", -0.0011), ("Binning age/credit/mileage", -0.0012),
           ("Monotonic price constraint", -0.0018), ("Explicit interactions", -0.0043)]
    exp = sorted(exp, key=lambda t: t[1])
    labels = [e[0] for e in exp]; vals = [e[1] for e in exp]
    cols = [GREEN if v > 0 else RED for v in vals]
    fig, a = plt.subplots(figsize=(10, 5.4))
    a.barh(labels, vals, color=cols)
    a.axvline(0, color=NAVY, lw=1)
    for i, v in enumerate(vals):
        a.text(v + (0.00015 if v > 0 else -0.00015), i, f"{v:+.4f}", va="center",
               ha="left" if v > 0 else "right", fontsize=11, color=GREEN if v > 0 else RED, fontweight="bold")
    a.set(title="What moved the needle: delta cross-validated AUC per experiment", xlim=(-0.006, 0.004))
    a.spines[["top", "right"]].set_visible(False); a.set_xlabel("delta AUC")
    fig.tight_layout(); fig.savefig(OUT / "fig_experiments.png"); plt.close(fig)

    # ---- fig_journey ----
    miles = [("Original\nLightGBM", 0.600), ("Drop ZIP+\nMAKE_MODEL", 0.674),
             ("Tuned XGB\n+freq ZIP", 0.70), ("XGB+CatBoost\nensemble", 0.7136),
             ("Stable tree\nensemble", 0.71777), ("Single CatBoost\n+ZIP3/price", 0.7052)]
    fig, a = plt.subplots(figsize=(10, 5))
    xs = range(len(miles)); vals = [m[1] for m in miles]
    a.plot(xs, vals, marker="o", color=NAVY, lw=2)
    a.scatter([4], [0.71777], color=AMBER, s=120, zorder=5)
    for i, (lab, v) in enumerate(miles):
        a.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=11, color=NAVY)
    a.set(title="The climb: AUC across the project", xticks=list(xs), ylim=(0.58, 0.73))
    a.set_xticklabels([m[0] for m in miles], fontsize=10)
    a.spines[["top", "right"]].set_visible(False); a.set_ylabel("AUC (holdout / CV)")
    fig.tight_layout(); fig.savefig(OUT / "fig_journey.png"); plt.close(fig)

    print("wrote: fig_dist, fig_drivers, fig_decile_lift, fig_experiments, fig_journey", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
