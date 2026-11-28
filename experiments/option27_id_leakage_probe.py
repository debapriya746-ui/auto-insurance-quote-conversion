"""Leakage probe: does POLICY_ID ORDERING carry target autocorrelation?

Sort rows by POLICY_ID, then test three 'nothing-real' features:
  1. id_num     - the numeric ID
  2. position   - rank in ID order (monotonic copy of ID)
  3. nbr_rate   - LEAK-FREE rolling conversion rate over the W nearest-by-ID rows,
                  using ONLY train targets, excluding self (so validation rows never
                  see their own or other validation labels).
Train on train, score AUC on validation. AUC >> 0.50 from these alone = ID ordering
leaks. Done correctly (leak-free) so a positive result is real, not construction noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src import quote_conversion as qc

W = 50  # neighbors on each side


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _idnum(df):
    return pd.to_numeric(df["POLICY_ID"].str.replace("policy_", "", regex=False), errors="coerce")


def main():
    tr = _read("train_policy")
    va = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]

    d = pd.concat([
        pd.DataFrame({"id": _idnum(tr), "y": tr["CONVERT_IND"].astype(int), "is_train": 1}),
        pd.DataFrame({"id": _idnum(va), "y": vt.reindex(va["POLICY_ID"]).astype(int).to_numpy(), "is_train": 0}),
    ], ignore_index=True).dropna(subset=["id"]).sort_values("id").reset_index(drop=True)

    d["position"] = np.arange(len(d))
    # leak-free neighbor conversion rate: train targets only, exclude self
    yt = (d["y"] * d["is_train"]).to_numpy(float)   # train target, 0 for valid rows
    tr_mask = d["is_train"].to_numpy(float)
    cs_y = np.concatenate([[0.0], np.cumsum(yt)])
    cs_n = np.concatenate([[0.0], np.cumsum(tr_mask)])
    n = len(d)
    nbr = np.full(n, np.nan)
    for i in range(n):
        lo, hi = max(0, i - W), min(n, i + W + 1)
        s_y = cs_y[hi] - cs_y[lo]
        s_n = cs_n[hi] - cs_n[lo]
        if d.at[i, "is_train"] == 1:          # exclude self if it is a train row
            s_y -= d.at[i, "y"]; s_n -= 1
        nbr[i] = s_y / s_n if s_n > 0 else np.nan
    d["nbr_rate"] = nbr
    prior = d.loc[d["is_train"] == 1, "y"].mean()
    d["nbr_rate"] = d["nbr_rate"].fillna(prior)

    tr_rows = d[d["is_train"] == 1]
    va_rows = d[d["is_train"] == 0]
    yv = va_rows["y"].to_numpy()

    def auc_feats(cols):
        m = LogisticRegression(max_iter=1000)
        m.fit(tr_rows[cols], tr_rows["y"])
        return roc_auc_score(yv, m.predict_proba(va_rows[cols])[:, 1])

    print(f"Neighbors per side W={W}; validation rows={len(va_rows)}\n")
    print(f"id alone                 valid AUC: {auc_feats(['id']):.4f}")
    print(f"position alone           valid AUC: {auc_feats(['position']):.4f}")
    print(f"nbr_rate alone           valid AUC: {auc_feats(['nbr_rate']):.4f}")
    print(f"all three together       valid AUC: {auc_feats(['id','position','nbr_rate']):.4f}")
    # univariate direction of nbr_rate
    print(f"\nnbr_rate univariate AUC: {max(roc_auc_score(yv, va_rows['nbr_rate']), 1-roc_auc_score(yv, va_rows['nbr_rate'])):.4f}")
    print("Interpretation: ~0.50 = no ID-ordering leakage; >>0.50 = ID order carries target structure.")
    print("DONE")


if __name__ == "__main__":
    main()
