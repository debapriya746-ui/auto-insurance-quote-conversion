"""Deep dig: time structure (QUOTE_DT) + full re-audit of every raw policy column.

The model trailed the leaderboard (0.715 vs >=0.72 for most teams), which usually means an underused
strong feature. Check: (1) does conversion trend/seasonality over 2015-2018 carry
signal we only coarsely capture? (2) is train/holdout a RANDOM or TIME split?
(3) re-screen EVERY policy column's univariate AUC / conversion spread to catch
anything we mis-handled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import quote_conversion as qc


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _uni(x, y):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    m = x.notna()
    if m.sum() < 50 or y[m].nunique() < 2 or x[m].nunique() < 2:
        return np.nan
    return max(roc_auc_score(y[m], x[m]), 1 - roc_auc_score(y[m], x[m]))


def main():
    pol = _read("train_policy")
    y = pol["CONVERT_IND"].astype(int)
    dt = pd.to_datetime(pol["QUOTE_DT"], errors="coerce")
    days = (dt - dt.min()).dt.days

    print("=== Conversion rate by YEAR ===")
    print(pol.assign(yr=dt.dt.year, y=y).groupby("yr")["y"].agg(["mean", "size"]).round(4).to_string())

    print("\n=== Conversion rate by YEAR-QUARTER ===")
    yq = dt.dt.year.astype(str) + "Q" + dt.dt.quarter.astype(str)
    g = pol.assign(yq=yq, y=y).groupby("yq")["y"].agg(["mean", "size"])
    print(g.round(4).to_string())
    print(f"quarter spread: {g['mean'].max()-g['mean'].min():.4f}")

    print("\n=== Conversion by MONTH-of-year ===")
    gm = pol.assign(m=dt.dt.month, y=y).groupby("m")["y"].mean()
    print(f"month spread: {gm.max()-gm.min():.4f}  (min {gm.idxmin()}={gm.min():.3f}, max {gm.idxmax()}={gm.max():.3f})")

    print("\n=== Univariate AUC of time features ===")
    print(f"days_since_start : {_uni(days, y):.4f}")
    print(f"year             : {_uni(dt.dt.year, y):.4f}")
    print(f"month            : {_uni(dt.dt.month, y):.4f}")
    print(f"quarter          : {_uni(dt.dt.quarter, y):.4f}")
    print(f"day_of_week      : {_uni(dt.dt.dayofweek, y):.4f}")
    print(f"day_of_month     : {_uni(dt.dt.day, y):.4f}")

    # train vs holdout temporal overlap
    hol = _read("holdout_features")
    hdt = pd.to_datetime(hol["QUOTE_DT"], errors="coerce")
    print(f"\nTrain dates {dt.min().date()}..{dt.max().date()} | Holdout {hdt.min().date()}..{hdt.max().date()}")

    print("\n=== Univariate AUC of ALL policy numeric columns ===")
    skip = {"POLICY_ID", "CONVERT_IND", "QUOTE_DT", "CALL_NOTE", "SPLIT_FLAG"}
    rows = []
    for c in pol.columns:
        if c in skip:
            continue
        s = pd.to_numeric(pol[c], errors="coerce")
        if s.notna().mean() > 0.3 and s.nunique() > 2:
            rows.append((c, _uni(pol[c], y)))
    rows.sort(key=lambda t: (np.nan_to_num(t[1]),), reverse=True)
    for c, a in rows:
        print(f"  {c:<22}{a:>8.4f}")

    print("\n=== Categorical conversion-rate spread (ALL string cols) ===")
    for c in pol.columns:
        if c in skip:
            continue
        if pol[c].dtype == object or str(pol[c].dtype).startswith("string"):
            gg = pol.assign(y=y).groupby(c)["y"].agg(["mean", "size"])
            gg = gg[gg["size"] >= 50]
            if len(gg) >= 2:
                print(f"  {c:<20} spread={gg['mean'].max()-gg['mean'].min():.4f}  n_levels={len(gg)}")


if __name__ == "__main__":
    main()
