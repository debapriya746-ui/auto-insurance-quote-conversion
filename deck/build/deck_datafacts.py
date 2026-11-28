"""Dataset facts for the deck's data-overview slide."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
from variable_selection.vs_common import load_raw

lab, hp, drv, veh = load_raw()
print("=== TABLE SHAPES ===")
tp = pd.read_csv(ROOT / "2026-travelers-umc-training/training/policies_train.csv")
vp = pd.read_csv(ROOT / "2026-travelers-umc-validation/validation/policies_validate_features.csv")
print(f"policies_train      {tp.shape[0]:>7,} rows x {tp.shape[1]:>3} cols")
print(f"policies_validate   {vp.shape[0]:>7,} rows x {vp.shape[1]:>3} cols")
print(f"policies_holdout    {hp.shape[0]:>7,} rows x {hp.shape[1]:>3} cols")
print(f"labeled pooled      {lab.shape[0]:>7,} rows x {lab.shape[1]:>3} cols")
print(f"drivers  (all)      {drv.shape[0]:>7,} rows x {drv.shape[1]:>3} cols")
print(f"vehicles (all)      {veh.shape[0]:>7,} rows x {veh.shape[1]:>3} cols")

y = lab.CONVERT_IND.astype(int)
print(f"\ntarget: {y.sum():,} converters / {len(y):,} = {y.mean():.4%}")
print(f"class imbalance: 1 buyer per {1 / y.mean():.1f} quotes")
dt = pd.to_datetime(lab.QUOTE_DT)
print(f"quote dates: {dt.min().date()} to {dt.max().date()}")
print("\nquotes and conversion by year:")
g = pd.DataFrame({"y": y, "year": dt.dt.year}).groupby("year").y.agg(["size", "sum", "mean"])
g.columns = ["quotes", "converters", "rate"]
print(g.assign(rate=lambda d: (d.rate * 100).round(2)).to_string())

print("\n=== HOLDOUT COMPARISON (drift) ===")
hdt = pd.to_datetime(hp.QUOTE_DT)
print(f"holdout quote dates: {hdt.min().date()} to {hdt.max().date()}")
print(f"holdout rows: {len(hp):,}")

print("\n=== PER-QUOTE CHILD ROWS ===")
d_lab = drv[drv.POLICY_ID.isin(lab.POLICY_ID)]
v_lab = veh[veh.POLICY_ID.isin(lab.POLICY_ID)]
print(f"drivers per quote:  mean {d_lab.groupby('POLICY_ID').size().mean():.2f}  "
      f"range {d_lab.groupby('POLICY_ID').size().min()}-{d_lab.groupby('POLICY_ID').size().max()}")
print(f"vehicles per quote: mean {v_lab.groupby('POLICY_ID').size().mean():.2f}  "
      f"range {v_lab.groupby('POLICY_ID').size().min()}-{v_lab.groupby('POLICY_ID').size().max()}")
vr = v_lab.groupby("POLICY_ID").size().reindex(lab.POLICY_ID).fillna(0)
tot = pd.to_numeric(lab.TOTAL_NUM_VEH, errors="coerce").values
print(f"TOTAL_NUM_VEH disagrees with listed vehicle rows in {(vr.values != tot).mean():.1%} of quotes")

print("\n=== MISSINGNESS (labeled policies, columns with any) ===")
m = lab.isna().mean().sort_values(ascending=False)
print((m[m > 0] * 100).round(2).to_string())
print("\n=== MISSINGNESS drivers/vehicles ===")
for nm, t in [("drivers", drv), ("vehicles", veh)]:
    mm = t.isna().mean()
    mm = mm[mm > 0]
    print(f"{nm}: {dict((k, round(v * 100, 2)) for k, v in mm.items()) if len(mm) else 'none'}")

print("\n=== PREMIUM ===")
q = pd.to_numeric(lab.QUOTED_AMT, errors="coerce")
print(q.describe(percentiles=[.01, .25, .5, .75, .99]).round(0).to_string())

print("\n=== CHANNEL (the negative finding) ===")
ch = pd.DataFrame({"y": y, "c": lab.QUOTE_CHANNEL}).groupby("c").y.agg(["size", "mean"])
print(ch.assign(rate_pct=lambda d: (d["mean"] * 100).round(2)).drop(columns="mean").to_string())

print("\n=== CALL_NOTE leakage audit ===")
cn = lab.CALL_NOTE if "CALL_NOTE" in lab else None
if cn is not None:
    has = cn.notna() & (cn.astype(str).str.strip() != "")
    cs = pd.to_numeric(lab.CREDIT_SCORE, errors="coerce")
    print(f"notes present: {has.sum():,} of {len(lab):,} labeled quotes ({has.mean():.1%})")
    print(f"present in validation rows: {has[lab.SOURCE == 'validation'].sum()}")
    print(f"CREDIT_SCORE>=600 and note present: {((cs >= 600) & has).sum():,}")
    print(f"CREDIT_SCORE>=600 and note ABSENT: {((cs >= 600) & ~has).sum()}")
    print(f"CREDIT_SCORE<600 and note present: {((cs < 600) & has).sum()}")
    print(f"conversion with note {y[has].mean():.2%} vs without {y[~has].mean():.2%}")
    print(f"'CALL_NOTE' in holdout columns: {'CALL_NOTE' in hp.columns}")
