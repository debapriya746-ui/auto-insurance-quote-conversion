"""Geo Step 1 REDONE with NESTED cross-fitting (the earlier 0.7229 was leakage).

Bug before: one global OOF encoding computed on the same 5 folds used for model CV,
so a model-training row's encoding used folds that include the model's validation
fold -> validation labels leaked into training encodings. Fix: for each OUTER model
fold, compute the ZIP EB encoding ONLY from that fold's training rows (inner 5-fold
cross-fit for the training rows; full-train map for the validation rows). The outer
validation fold's labels never enter any encoding. This is the honest test.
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
K = 20.0
STABLE = json.load(open(qc.OUTPUT_DIR / "stable_feature_sets.json"))["stable_strict"]


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _fit_eb(df):
    g = df["y"].mean()
    df = df.assign(_cell=df["STATE_CD"].astype(str) + "|" + df["CAT_ZONE"].astype(str))
    st = df.groupby("STATE_CD")["y"].agg(["sum", "size"])
    state_est = ((st["sum"] + K * g) / (st["size"] + K)).to_dict()
    cell = df.groupby(["_cell", "STATE_CD"])["y"].agg(["sum", "size"]).reset_index()
    cell_est = {r["_cell"]: (r["sum"] + K * state_est.get(r["STATE_CD"], g)) / (r["size"] + K) for _, r in cell.iterrows()}
    zp = df.groupby(["ZIP_CD", "_cell"])["y"].agg(["sum", "size"]).reset_index()
    zip_est = {r["ZIP_CD"]: (r["sum"] + K * cell_est.get(r["_cell"], g)) / (r["size"] + K) for _, r in zp.iterrows()}
    return {"g": g, "state": state_est, "cell": cell_est, "zip": zip_est}


def _transform_eb(df, m):
    cell = df["STATE_CD"].astype(str) + "|" + df["CAT_ZONE"].astype(str)
    out = np.empty(len(df))
    for i, (z, c, s) in enumerate(zip(df["ZIP_CD"], cell, df["STATE_CD"])):
        out[i] = m["zip"].get(z) if z in m["zip"] else m["cell"].get(c) if c in m["cell"] else m["state"].get(s, m["g"])
    return out


def main():
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)

    def build(pol, d, v):
        return xgb._build_features(pol, d, v).reset_index(drop=True)
    X = pd.concat([build(tr_pol, _read("train_drivers"), _read("train_vehicles")),
                   build(va_pol, _read("valid_drivers"), _read("valid_vehicles"))], ignore_index=True)
    geo = pd.DataFrame({"STATE_CD": X["STATE_CD"].astype(str), "CAT_ZONE": X["CAT_ZONE"],
                        "ZIP_CD": X["ZIP_CD"].astype(str), "y": y.values})
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))

    def run(cols_fn, label):
        oof = np.zeros(len(y)); fa = []
        for ti, vi in folds:
            # nested encoding: inner cross-fit for train rows, full-train map for val rows
            gtr = geo.iloc[ti].reset_index(drop=True); ytr = y.iloc[ti].reset_index(drop=True)
            enc_tr = np.zeros(len(ti))
            for it, iv in StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(gtr, ytr):
                enc_tr[iv] = _transform_eb(gtr.iloc[iv], _fit_eb(gtr.iloc[it]))
            full_map = _fit_eb(gtr)
            enc_va = _transform_eb(geo.iloc[vi], full_map)

            Xtr = X.iloc[ti].copy().reset_index(drop=True); Xva = X.iloc[vi].copy().reset_index(drop=True)
            Xtr["ZIP_EB_HIER"] = enc_tr; Xva["ZIP_EB_HIER"] = enc_va
            cols = cols_fn()
            cat = [c for c in Xtr[cols].columns if c in X.select_dtypes(include=["object", "string", "category"]).columns]
            st = Xtr[cols].copy(); sv = Xva[cols].copy()
            for c in cat:
                st[c] = st[c].astype("object").where(st[c].notna(), "__MISSING__").astype(str)
                sv[c] = sv[c].astype("object").where(sv[c].notna(), "__MISSING__").astype(str)
            m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                                   eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
            m.fit(Pool(st, ytr, cat_features=cat))
            p = m.predict_proba(Pool(sv, cat_features=cat))[:, 1]
            oof[vi] = p; fa.append(roc_auc_score(y.iloc[vi], p))
        print(f"{label:<34} OOF {roc_auc_score(y, oof):.4f}  fold {np.mean(fa):.4f} +/- {np.std(fa):.4f}", flush=True)
        return roc_auc_score(y, oof)

    base = run(lambda: STABLE, "stable-32 (baseline)")
    print("\nGeo Step 1 (NESTED cross-fit, leak-free):", flush=True)
    a = run(lambda: [c for c in STABLE if c != "ZIP_CD"] + ["ZIP_EB_HIER"], "A: replace ZIP with EB-hier")
    b = run(lambda: STABLE + ["ZIP_EB_HIER"], "B: keep ZIP + add EB-hier")
    print(f"\nDeltas vs {base:.4f}:  A {a-base:+.4f}   B {b-base:+.4f}", flush=True)
    print("(earlier leaky run falsely showed B +0.0211)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
