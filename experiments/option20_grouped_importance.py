"""Grouped-permutation stable importance (fixes correlated-feature underestimation).

Per-feature permutation underestimates a family's importance: when DRIVER_AGE_
{mean,min,max,std} are correlated, shuffling one lets the model recover signal from
its siblings. Here we GROUP each base variable's stat family (strip the trailing
_mean/_min/_max/_std/_mode/_nunique) and permute the whole group jointly, so the
family's full contribution is measured. Cross-fold (5), n_repeats=2, report
mean +/- SD and fold sign-consistency. Then test CV OOF with only stable groups.

Baselines: CatBoost all-feature OOF 0.6991, stable-32 OOF 0.7017.
"""

from __future__ import annotations

import json
import re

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
STAT_SUFFIX = re.compile(r"_(mean|min|max|std|mode|nunique)$")


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _group_of(col):
    return STAT_SUFFIX.sub("", col)  # strip stat suffix -> family key; else itself


def _fit(Xtr, ytr, cat):
    m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                           eval_metric="AUC", random_seed=SEED, verbose=False,
                           thread_count=-1, **CATBOOST_TUNED)
    m.fit(Pool(Xtr, ytr, cat_features=cat))
    return m


def _oof_auc(X, y, cat, cols):
    oof = np.zeros(len(y)); sub = X[cols]; subcat = [c for c in cat if c in cols]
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

    groups = {}
    for c in X.columns:
        groups.setdefault(_group_of(c), []).append(c)
    print(f"{len(X.columns)} features -> {len(groups)} groups", flush=True)

    fold_imp = {g: [] for g in groups}
    rng = np.random.default_rng(SEED)
    for k, (ti, vi) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y), 1):
        m = _fit(X.iloc[ti], y.iloc[ti], cat)
        Xv = X.iloc[vi].reset_index(drop=True); yv = y.iloc[vi].reset_index(drop=True)
        base = roc_auc_score(yv, m.predict_proba(Pool(Xv, cat_features=cat))[:, 1])
        for g, gcols in groups.items():
            drops = []
            for _ in range(N_REPEATS):
                perm = rng.permutation(len(Xv))
                Xp = Xv.copy()
                for c in gcols:
                    Xp[c] = Xv[c].values[perm]  # joint permutation keeps intra-group structure
                a = roc_auc_score(yv, m.predict_proba(Pool(Xp, cat_features=cat))[:, 1])
                drops.append(base - a)
            fold_imp[g].append(np.mean(drops))
        print(f"fold {k}/5 done (base {base:.4f})", flush=True)

    rows = []
    for g, gcols in groups.items():
        arr = np.array(fold_imp[g])
        rows.append((g, len(gcols), arr.mean(), arr.std(), int((arr > 0).sum())))
    imp = pd.DataFrame(rows, columns=["group", "n_feats", "mean_imp", "sd_imp", "pos_folds"]).sort_values(
        "mean_imp", ascending=False).reset_index(drop=True)
    imp.to_csv(qc.OUTPUT_DIR / "grouped_permutation_importance.csv", index=False)
    print("\n=== Groups ranked by mean importance (mean +/- SD, stability /5) ===", flush=True)
    print(imp.to_string(index=False), flush=True)

    stable_groups = imp[(imp["mean_imp"] > 0) & (imp["pos_folds"] >= 4)]["group"].tolist()
    stable_feats = [c for g in stable_groups for c in groups[g]]
    print(f"\nStable groups: {len(stable_groups)} -> {len(stable_feats)} features", flush=True)

    base_all = _oof_auc(X, y, cat, X.columns.tolist())
    a_stable = _oof_auc(X, y, cat, stable_feats)
    print(f"\nALL features OOF:            {base_all:.4f}", flush=True)
    print(f"Stable-GROUP features OOF:   {a_stable:.4f}  (per-feature stable-32 was 0.7017)", flush=True)
    json.dump({"stable_groups": stable_groups, "stable_group_feats": stable_feats},
              open(qc.OUTPUT_DIR / "stable_group_feats.json", "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
