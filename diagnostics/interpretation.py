"""GBM interpretation for the writeup: SHAP + partial dependence + category effects.

Answers the rubric: which variables explain conversion and HOW (direction/shape).
Trains the stable-32 CatBoost on all labeled data, computes exact SHAP values
(CatBoost native), and writes:
  outputs/shap_importance.csv        mean|SHAP| ranking + direction
  outputs/shap_bar.png               mean|SHAP| importance
  outputs/shap_beeswarm.png          SHAP summary (direction + spread)
  outputs/shap_dependence.png        SHAP vs value for top numeric features
  outputs/pdp.png                    partial dependence for top numeric features
and prints a plain-language interpretation.
"""

from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from catboost import CatBoostClassifier, Pool

from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
OUT = qc.OUTPUT_DIR
STABLE = json.load(open(OUT / "stable_feature_sets.json"))["stable_strict"]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    X = pd.concat([xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles")),
                   xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))],
                  ignore_index=True)[STABLE]
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    Xp = X.copy()
    for c in cat:
        Xp[c] = Xp[c].astype("object").where(Xp[c].notna(), "__MISSING__").astype(str)

    model = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                               eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
    model.fit(Pool(Xp, y, cat_features=cat))

    pool = Pool(Xp, y, cat_features=cat)
    sv = model.get_feature_importance(pool, type="ShapValues")  # (n, F+1); last col = base
    base_val = sv[0, -1]; sv = sv[:, :-1]

    # numeric encoding for plotting (cats -> codes)
    Xnum = X.copy()
    code_maps = {}
    for c in cat:
        codes, uniques = pd.factorize(Xp[c])
        Xnum[c] = codes; code_maps[c] = list(uniques)

    mean_abs = np.abs(sv).mean(0)
    # direction: sign of corr between shap and (numeric) feature value
    direction = []
    for j, c in enumerate(X.columns):
        v = Xnum[c].to_numpy(float)
        mask = np.isfinite(v)
        cc = (np.corrcoef(sv[mask, j], v[mask])[0, 1]
              if mask.sum() > 10 and np.std(v[mask]) > 0 else 0.0)
        direction.append(0.0 if np.isnan(cc) else cc)
    imp = pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs,
                        "shap_value_corr": direction}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp["direction"] = np.where(imp["shap_value_corr"] > 0.02, "higher->MORE convert",
                         np.where(imp["shap_value_corr"] < -0.02, "higher->LESS convert", "mixed/nonlinear"))
    imp.to_csv(OUT / "shap_importance.csv", index=False)

    # bar plot
    top = imp.head(15)[::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(top["feature"], top["mean_abs_shap"], color="#2b6cb0")
    plt.xlabel("mean |SHAP| (impact on conversion log-odds)"); plt.title("Feature importance (SHAP) — top 15")
    plt.tight_layout(); plt.savefig(OUT / "shap_bar.png", dpi=160); plt.close()

    # beeswarm
    expl = shap.Explanation(values=sv, base_values=np.repeat(base_val, len(sv)),
                            data=Xnum.to_numpy(float), feature_names=list(X.columns))
    plt.figure()
    shap.plots.beeswarm(expl, max_display=15, show=False)
    plt.tight_layout(); plt.savefig(OUT / "shap_beeswarm.png", dpi=160); plt.close()

    # SHAP dependence for top numeric features
    num_top = [c for c in imp["feature"] if c not in cat][:4]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for i, c in enumerate(num_top):
        j = list(X.columns).index(c); a = ax[i // 2, i % 2]
        a.scatter(X[c], sv[:, j], s=4, alpha=0.3, color="#2b6cb0")
        a.axhline(0, color="gray", lw=0.8); a.set(xlabel=c, ylabel=f"SHAP ({c})")
    fig.suptitle("SHAP dependence — how each value shifts conversion"); fig.tight_layout()
    fig.savefig(OUT / "shap_dependence.png", dpi=160); plt.close(fig)

    # partial dependence (manual) for top numeric
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for i, c in enumerate(num_top):
        grid = np.quantile(X[c].dropna(), np.linspace(0.02, 0.98, 20))
        pd_vals = []
        Xtmp = Xp.copy()
        for g in grid:
            Xtmp[c] = g
            pd_vals.append(model.predict_proba(Pool(Xtmp, cat_features=cat))[:, 1].mean())
        a = ax[i // 2, i % 2]
        a.plot(grid, pd_vals, marker="o", color="#2b6cb0")
        a.set(xlabel=c, ylabel="avg P(convert)", title=f"PDP: {c}")
    fig.suptitle("Partial dependence — average predicted conversion"); fig.tight_layout()
    fig.savefig(OUT / "pdp.png", dpi=160); plt.close(fig)

    # category-level effects (mean SHAP by level) for key categoricals
    print("=== Top 15 features by mean|SHAP| ===", flush=True)
    print(imp.head(15).to_string(index=False), flush=True)
    print("\n=== Category-level effects (mean SHAP by level; + = pushes conversion up) ===", flush=True)
    for c in ["STATE_CD", "PRIOR_CARRIER_GRP", "COV_PKG_TYPE", "DISCOUNT_IND"]:
        if c not in X.columns:
            continue
        j = list(X.columns).index(c)
        s = pd.Series(sv[:, j]).groupby(Xp[c].values).mean().sort_values()
        print(f"\n{c}: lowest {dict(s.head(3).round(3))}  | highest {dict(s.tail(3).round(3))}", flush=True)
    print(f"\nSaved plots + shap_importance.csv to {OUT}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
