"""Deep look: screen candidate NEW features by univariate signal vs CONVERT_IND.

Before building anything into the model, measure how well each candidate feature
alone ranks conversion (univariate AUC; 0.5 = no signal). Focuses on underused /
structural fields: shopping behavior, ownership mix, and cross-table consistency
(stated counts vs actual driver/vehicle rows).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import quote_conversion as qc


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def _uni_auc(x, y):
    x = pd.Series(x).astype(float)
    m = x.notna()
    if m.sum() < 50 or y[m].nunique() < 2 or x[m].nunique() < 2:
        return np.nan
    auc = roc_auc_score(y[m], x[m])
    return max(auc, 1 - auc)  # direction-agnostic strength


def main():
    pol = _read("train_policy")
    drv = _read("train_drivers")
    veh = _read("train_vehicles")
    y = pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int)
    pid = pol["POLICY_ID"]

    drv_count = drv.groupby("POLICY_ID").size().reindex(pid).fillna(0).to_numpy()
    veh_count = veh.groupby("POLICY_ID").size().reindex(pid).fillna(0).to_numpy()
    owned_actual = veh[veh["OWNERSHIP_TYPE"].astype("string").str.lower().eq("owned")] \
        .groupby("POLICY_ID").size().reindex(pid).fillna(0).to_numpy()

    pol = pol.reset_index(drop=True)
    yv = y.reindex(pid).to_numpy()

    cands = {}
    # --- cross-table consistency ---
    cands["driver_count_mismatch"] = (pol["NUM_DRIVERS"].to_numpy() - drv_count)
    cands["vehicle_count_mismatch"] = (pol["TOTAL_NUM_VEH"].to_numpy() - veh_count)
    cands["abs_driver_mismatch"] = np.abs(pol["NUM_DRIVERS"].to_numpy() - drv_count)
    cands["abs_vehicle_mismatch"] = np.abs(pol["TOTAL_NUM_VEH"].to_numpy() - veh_count)
    cands["owned_count_mismatch"] = (pol["NUM_OWNED_VEH"].to_numpy() - owned_actual)
    cands["sum_veh_types_vs_total"] = (
        pol[["NUM_OWNED_VEH", "NUM_LEASED_VEH", "NUM_LOANED_VEH"]].sum(axis=1).to_numpy()
        - pol["TOTAL_NUM_VEH"].to_numpy())
    # --- ownership mix ---
    tot = pol["TOTAL_NUM_VEH"].replace(0, np.nan).to_numpy()
    cands["owned_ratio"] = pol["NUM_OWNED_VEH"].to_numpy() / tot
    cands["leased_ratio"] = pol["NUM_LEASED_VEH"].to_numpy() / tot
    cands["loaned_ratio"] = pol["NUM_LOANED_VEH"].to_numpy() / tot
    cands["veh_per_driver"] = pol["TOTAL_NUM_VEH"].to_numpy() / pol["NUM_DRIVERS"].replace(0, np.nan).to_numpy()
    # --- behavior / engagement (numeric-coercible) ---
    for col in ["MULTI_QUOTE_IND", "DAYS_TO_FOLLOWUP", "PRIOR_CLAIMS_CNT"]:
        cands[col] = pd.to_numeric(pol[col], errors="coerce").to_numpy()
    # --- reference: known-strong features ---
    cands["[ref] QUOTED_AMT"] = pd.to_numeric(pol["QUOTED_AMT"], errors="coerce").to_numpy()
    cands["[ref] CREDIT_SCORE"] = pd.to_numeric(pol["CREDIT_SCORE"], errors="coerce").to_numpy()

    rows = [(name, _uni_auc(v, pd.Series(yv))) for name, v in cands.items()]
    rows.sort(key=lambda t: (np.nan_to_num(t[1]), ), reverse=True)
    print(f"{'candidate feature':<28}{'univariate AUC':>16}")
    print("-" * 44)
    for name, auc in rows:
        tag = "  <- signal" if (not np.isnan(auc) and auc >= 0.53) else ""
        print(f"{name:<28}{auc:>16.4f}{tag}")

    # categorical behavior: conversion-rate spread
    print("\nConversion rate by category (spread = max-min):")
    for col in ["MULTI_QUOTE_IND", "QUOTE_CHANNEL", "PRIMARY_PARKING"]:
        g = pol.assign(y=yv).groupby(col)["y"].agg(["mean", "size"])
        g = g[g["size"] >= 50]
        print(f"  {col:<16} spread={g['mean'].max()-g['mean'].min():.4f}  "
              f"levels={dict(g['mean'].round(3))}")


if __name__ == "__main__":
    main()
