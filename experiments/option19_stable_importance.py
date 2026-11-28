"""Stable feature importance via cross-fold permutation importance.

Single-model split-gain importance is noisy. Permutation importance (drop in
held-out AUC when a feature is shuffled) measures TRUE contribution and is
model-agnostic. Computing it across 5 CV folds gives a mean AND a stability
signal (sign consistency across folds). We then test whether keeping only the
stably-important features improves CatBoost CV OOF over using all of them.

Baseline (all features) CatBoost 5-fold OOF = 0.6991.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
N_REPEATS = 2


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _fit(Xtr, ytr, cat):
    m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                           eval_metric="AUC", random_seed=SEED, verbose=False,
                           thread_count=-1, **CATBOOST_TUNED)
    m.fit(Pool(Xtr, ytr, cat_features=cat))
    return m


def _oof_auc(X, y, cat, cols):
    oof = np.zeros(len(y))
    sub = X[cols]
    subcat = [c for c in cat if c in cols]
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        m = _fit(sub.iloc[ti], y.iloc[ti], subcat)
        oof[vi] = m.predict_proba(Pool(sub.iloc[vi], cat_features=subcat))[:, 1]
    return roc_auc_score(y, oof)


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)
    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    X = pd.concat([train, valid], ignore_index=True)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for c in cat:
        X[c] = X[c].astype("object").where(X[c].notna(), "__MISSING__").astype(str)
    cols = X.columns.tolist()

    # permutation importance per fold
    fold_imp = {c: [] for c in cols}
    rng = np.random.default_rng(SEED)
    for k, (ti, vi) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y), 1):
        m = _fit(X.iloc[ti], y.iloc[ti], cat)
        Xv = X.iloc[vi].reset_index(drop=True); yv = y.iloc[vi].reset_index(drop=True)
        base = roc_auc_score(yv, m.predict_proba(Pool(Xv, cat_features=cat))[:, 1])
        for c in cols:
            drops = []
            for _ in range(N_REPEATS):
                Xp = Xv.copy()
                Xp[c] = Xv[c].values[rng.permutation(len(Xv))]
                a = roc_auc_score(yv, m.predict_proba(Pool(Xp, cat_features=cat))[:, 1])
                drops.append(base - a)
            fold_imp[c].append(np.mean(drops))
        print(f"fold {k}/5 done (base AUC {base:.4f})", flush=True)

    # aggregate: mean importance + stability (folds with positive importance)
    rows = []
    for c in cols:
        arr = np.array(fold_imp[c])
        rows.append((c, arr.mean(), arr.std(), int((arr > 0).sum())))
    imp = pd.DataFrame(rows, columns=["feature", "mean_imp", "std_imp", "pos_folds"]).sort_values(
        "mean_imp", ascending=False).reset_index(drop=True)
    imp.to_csv(qc.OUTPUT_DIR / "stable_permutation_importance.csv", index=False)

    print("\n=== Top 20 by mean permutation importance (pos_folds = stability /5) ===", flush=True)
    print(imp.head(20).to_string(index=False), flush=True)

    # Stable-important selections
    stable_strict = imp[(imp["mean_imp"] > 0) & (imp["pos_folds"] >= 4)]["feature"].tolist()
    stable_loose = imp[imp["mean_imp"] > 0]["feature"].tolist()
    top30 = imp.head(30)["feature"].tolist()
    print(f"\nFeature counts: all={len(cols)}  mean>0&>=4/5 folds={len(stable_strict)}  "
          f"mean>0={len(stable_loose)}  top30={len(top30)}", flush=True)

    base_all = _oof_auc(X, y, cat, cols)
    print(f"\n{'feature set':<28}{'n':>5}{'CV OOF AUC':>12}", flush=True)
    print("-" * 45, flush=True)
    print(f"{'ALL features':<28}{len(cols):>5}{base_all:>12.4f}", flush=True)
    for name, sel in (("stable (mean>0 & >=4/5)", stable_strict),
                      ("stable-loose (mean>0)", stable_loose),
                      ("top 30 by mean", top30)):
        a = _oof_auc(X, y, cat, sel)
        flag = "  <-- better" if a > base_all else ""
        print(f"{name:<28}{len(sel):>5}{a:>12.4f}{flag}", flush=True)
    (qc.OUTPUT_DIR / "stable_feature_sets.json").write_text(
        json.dumps({"stable_strict": stable_strict, "stable_loose": stable_loose}, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
