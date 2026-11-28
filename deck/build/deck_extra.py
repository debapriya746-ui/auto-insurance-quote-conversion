"""Remaining numbers for the deck: volume drop, member correlation, era counts."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
from variable_selection.vs_common import load_raw

lab, hp, drv, veh = load_raw()
dt = pd.to_datetime(lab.QUOTE_DT)
m = dt.dt.to_period("M").value_counts().sort_index()
print("=== monthly volume around the break ===")
print(m.loc["2016-10":"2017-04"].to_string())
pre = m.loc["2016-01":"2016-12"].mean()
post = m.loc["2017-01":"2017-12"].mean()
print(f"\n2016 monthly mean {pre:.0f} -> 2017 monthly mean {post:.0f}  = {(post/pre - 1):.1%}")
print(f"Dec 2016 {m.loc['2016-12']} -> Jan 2017 {m.loc['2017-01']}  = {(m.loc['2017-01']/m.loc['2016-12'] - 1):.1%}")
print(f"2018 monthly mean {m.loc['2018-01':'2018-12'].mean():.0f}")

era = np.where(dt.dt.year >= 2017, "2017-18", "2015-16")
y = lab.CONVERT_IND.astype(int).to_numpy()
print("\n=== era split ===")
print(pd.DataFrame({"y": y, "era": era}).groupby("era").y.agg(["size", "sum", "mean"]).to_string())

print("\n=== member rank correlation (repeat 0 OOF) ===")
M = ["cb", "cb_era", "xgb", "ebm"]
oof = {k: np.load(ROOT / "variable_selection/outputs" / f"step10_oof_{k}.npy")[0] for k in M}
c = pd.DataFrame(oof).corr(method="spearman")
print(c.round(3).to_string())
off = c.where(~np.eye(4, dtype=bool)).stack()
print(f"off-diagonal range: {off.min():.3f} to {off.max():.3f}")

print("\n=== duplicate / dropped raw columns ===")
tp = pd.read_csv(ROOT / "2026-travelers-umc-training/training/policies_train.csv")
print("policies_train columns:", list(tp.columns))
