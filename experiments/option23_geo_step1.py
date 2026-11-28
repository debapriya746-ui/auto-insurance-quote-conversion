"""Geo Step 1: hierarchical empirical-Bayes ZIP shrinkage (leak-free, cross-fit).

Raw ZIP overfits sparse levels. Shrink each ZIP's conversion rate toward its
STATE x CAT_ZONE cell, the cell toward STATE, STATE toward global, weighted by
sample size (empirical Bayes, smoothing K). Nesting: ZIP < (STATE,CAT_ZONE) <
STATE < global (well-defined; CAT_ZONE isn't nested in STATE so the cell is the
proper parent). Encoding is cross-fit over the frozen 5 folds so each row's value
uses only OTHER folds' labels.

Evaluate (frozen StratifiedKFold 5, shuffle, 2026; CatBoost; pooled OOF + fold
mean+/-SD) three ways vs the stable-32 baseline (0.7017):
  A) replace raw ZIP_CD with ZIP_EB_HIER
  B) keep raw ZIP_CD and add ZIP_EB_HIER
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
FOLDS = None


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _fit_eb(df):
    """df has columns STATE_CD, CAT_ZONE, ZIP_CD, y. Returns nested EB maps."""
    g = df["y"].mean()
    df = df.assign(_cell=df["STATE_CD"].astype(str) + "|" + df["CAT_ZONE"].astype(str))
    st = df.groupby("STATE_CD")["y"].agg(["sum", "size"])
    state_est = ((st["sum"] + K * g) / (st["size"] + K)).to_dict()
    cell = df.groupby(["_cell", "STATE_CD"])["y"].agg(["sum", "size"]).reset_index()
    cell_est = {r["_cell"]: (r["sum"] + K * state_est.get(r["STATE_CD"], g)) / (r["size"] + K)
                for _, r in cell.iterrows()}
    zp = df.groupby(["ZIP_CD", "_cell"])["y"].agg(["sum", "size"]).reset_index()
    zip_est = {r["ZIP_CD"]: (r["sum"] + K * cell_est.get(r["_cell"], g)) / (r["size"] + K)
               for _, r in zp.iterrows()}
    return {"g": g, "state": state_est, "cell": cell_est, "zip": zip_est}


def _transform_eb(df, maps):
    cell = df["STATE_CD"].astype(str) + "|" + df["CAT_ZONE"].astype(str)
    out = np.empty(len(df))
    for i, (z, c, s) in enumerate(zip(df["ZIP_CD"], cell, df["STATE_CD"])):
        if z in maps["zip"]:
            out[i] = maps["zip"][z]
        elif c in maps["cell"]:
            out[i] = maps["cell"][c]
        elif s in maps["state"]:
            out[i] = maps["state"][s]
        else:
            out[i] = maps["g"]
    return out


def _oof(X, y, cols, label):
    catall = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    cat = [c for c in catall if c in cols]
    sub = X[cols].copy()
    for c in cat:
        sub[c] = sub[c].astype("object").where(sub[c].notna(), "__MISSING__").astype(str)
    oof = np.zeros(len(y)); fa = []
    for ti, vi in FOLDS:
        m = CatBoostClassifier(cat_features=cat, iterations=450, loss_function="Logloss",
                               eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1, **CATBOOST_TUNED)
        m.fit(Pool(sub.iloc[ti], y.iloc[ti], cat_features=cat))
        p = m.predict_proba(Pool(sub.iloc[vi], cat_features=cat))[:, 1]
        oof[vi] = p; fa.append(roc_auc_score(y.iloc[vi], p))
    print(f"{label:<36} OOF {roc_auc_score(y, oof):.4f}  fold {np.mean(fa):.4f} +/- {np.std(fa):.4f}", flush=True)
    return roc_auc_score(y, oof)


def main():
    global FOLDS
    tr_pol = _read("train_policy"); va_pol = _read("valid_features")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)

    def build(pol, d, v):
        return xgb._build_features(pol, d, v).reset_index(drop=True)
    tr = build(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    va = build(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    X = pd.concat([tr, va], ignore_index=True)[list(dict.fromkeys(STABLE + ["STATE_CD", "CAT_ZONE", "ZIP_CD"]))]
    FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))

    # cross-fit OOF hierarchical EB encoding
    geo = pd.DataFrame({"STATE_CD": X["STATE_CD"].astype(str), "CAT_ZONE": X["CAT_ZONE"],
                        "ZIP_CD": X["ZIP_CD"].astype(str), "y": y.values})
    enc = np.zeros(len(X))
    for ti, vi in FOLDS:
        maps = _fit_eb(geo.iloc[ti])
        enc[vi] = _transform_eb(geo.iloc[vi], maps)
    X["ZIP_EB_HIER"] = enc
    print(f"ZIP_EB_HIER range [{enc.min():.3f}, {enc.max():.3f}] mean {enc.mean():.3f}", flush=True)
    print(f"univariate AUC of ZIP_EB_HIER: {max(roc_auc_score(y, enc), 1-roc_auc_score(y, enc)):.4f}  "
          f"(raw ZIP target-enc was ~0.53)", flush=True)

    base = _oof(X, y, STABLE, "stable-32 (baseline)")
    print("\nGeo Step 1 variants:", flush=True)
    a = _oof(X, y, [c for c in STABLE if c != "ZIP_CD"] + ["ZIP_EB_HIER"], "A: replace ZIP with EB-hier")
    b = _oof(X, y, STABLE + ["ZIP_EB_HIER"], "B: keep ZIP + add EB-hier")
    print(f"\nDeltas vs baseline {base:.4f}:  A {a-base:+.4f}   B {b-base:+.4f}", flush=True)
    print("Verdict: a gain counts only if positive AND consistent across folds.", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
