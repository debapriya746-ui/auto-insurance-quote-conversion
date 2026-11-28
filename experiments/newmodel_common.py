"""Shared harness for the new-model candidates (option38 row-level, option39 EBM).

Every candidate is scored on the SAME frozen folds: train+validation pooled
(29,496 policies), RepeatedStratifiedKFold 5 x 3, seed 2026. Each script saves its
OOF predictions to outputs/newmodel_oof_<name>.npy (shape: repeats x n) so
newmodel_compare.py can do paired fold-level comparisons against the baseline.

Policy-level features = the current best model's set (stable-31 + primary driver
+ ZIP3 + PRICE_BIN5), built by generate_catboost_best._build.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from models.generate_catboost_best import _build, _prep
from src import quote_conversion as qc

SEED = 2026
N_SPLITS, N_REPEATS = 5, 3
OOF_DIR = qc.OUTPUT_DIR


def read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def load():
    """Return dict with labeled policy features X, target y, holdout H, raw tables, ids."""
    tp, vp, hp = read("train_policy"), read("valid_features"), read("holdout_features")
    td, vd, hd = read("train_drivers"), read("valid_drivers"), read("holdout_drivers")
    tv, vv, hv = read("train_vehicles"), read("valid_vehicles"), read("holdout_vehicles")

    ytr = tp.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    yva = vt.reindex(vp["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([ytr, yva], ignore_index=True).to_numpy()

    allq = pd.concat([pd.to_numeric(tp["QUOTED_AMT"], errors="coerce"),
                      pd.to_numeric(vp["QUOTED_AMT"], errors="coerce")], ignore_index=True)
    edges = list(allq.quantile([0, .2, .4, .6, .8, 1.0]).to_numpy())
    edges[0], edges[-1] = -np.inf, np.inf

    X = pd.concat([_build(tp, td, tv, edges), _build(vp, vd, vv, edges)], ignore_index=True)
    H = _build(hp, hd, hv, edges)
    cat = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    return dict(
        X=_prep(X, cat), H=_prep(H, cat), y=y, cat=cat,
        ids=pd.concat([tp["POLICY_ID"], vp["POLICY_ID"]], ignore_index=True).astype(str).to_numpy(),
        hold_ids=hp["POLICY_ID"].astype(str).to_numpy(),
        drivers=pd.concat([td, vd], ignore_index=True), vehicles=pd.concat([tv, vv], ignore_index=True),
        hold_drivers=hd, hold_vehicles=hv,
    )


def folds(y):
    """List of (repeat, fold, train_idx, valid_idx) - identical for every candidate."""
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    return [(k // N_SPLITS, k % N_SPLITS, tr, va) for k, (tr, va) in enumerate(rskf.split(np.zeros(len(y)), y))]


def save_oof(name, oof):
    np.save(OOF_DIR / f"newmodel_oof_{name}.npy", oof)


def load_oof(name):
    return np.load(OOF_DIR / f"newmodel_oof_{name}.npy")
