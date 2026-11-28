"""Error analysis for the final blend: where the ranking fails, and what it costs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
from variable_selection.vs_common import load_features

OUT = ROOT / "deck" / "tables"

X, y, H, lab, hp = load_features()
s = np.load(OUT / "score_rank_repeat0.npy")      # rank-average blend, repeat 0 OOF
p = np.load(OUT / "score_prob_repeat0.npy")      # probability blend, repeat 0 OOF
dt = pd.to_datetime(lab.QUOTE_DT.to_numpy())
era = np.where(dt.year >= 2017, "2017-18", "2015-16")
prem = lab.QUOTED_AMT.to_numpy(dtype=float)
N = len(y); BASE = y.mean()
print(f"n={N:,} base={BASE:.4%} auc_rank={roc_auc_score(y,s):.4f} auc_prob={roc_auc_score(y,p):.4f}")

d = pd.DataFrame(dict(y=y, s=s, p=p, era=era, prem=prem,
                      edu=X.EDU_SHARE.to_numpy(dtype=float),
                      age=X.AGE_MEAN.to_numpy(dtype=float),
                      credit=X.CREDIT_SCORE.to_numpy(dtype=float),
                      chan=lab.QUOTE_CHANNEL.astype(str).to_numpy(),
                      home=lab.HOME_POLICY_IND.astype(str).to_numpy(),
                      disc=lab.DISCOUNT_IND.astype(str).to_numpy(),
                      state=lab.STATE_CD.astype(str).to_numpy()))
d["dec"] = pd.qcut(-d.s, 10, labels=False) + 1

# ---- 1. segment AUC: where does the ranking work worse? ----
def seg(name, keys):
    rows = []
    for k, g in d.groupby(keys, observed=True):
        if g.y.nunique() < 2 or len(g) < 300: continue
        kk = int(np.ceil(len(g) * 0.10))
        top = g.nlargest(kk, "s")
        rows.append(dict(cut=name, level=str(k), n=len(g), rate=g.y.mean(),
                         auc=roc_auc_score(g.y, g.s), p10=top.y.mean(),
                         lift=top.y.mean() / g.y.mean(),
                         pred=g.p.mean(), brier=brier_score_loss(g.y, g.p)))
    return pd.DataFrame(rows)

d["premq"] = pd.qcut(d.prem, 4, labels=["Q1 cheapest", "Q2", "Q3", "Q4 dearest"])
segs = pd.concat([seg("era", "era"), seg("channel", "chan"), seg("premium quartile", "premq"),
                  seg("state", "state"), seg("home bundle", "home")], ignore_index=True)
segs.to_csv(OUT / "error_segments.csv", index=False)
print("\n=== segment performance ===")
print(segs.round(4).to_string(index=False))

# ---- 2. the two failure modes ----
top = d[d.dec == 1]
fp, tp = top[top.y == 0], top[top.y == 1]
bot = d[d.dec >= 6]
missed, captured = d[(d.y == 1) & (d.dec >= 6)], d[(d.y == 1) & (d.dec <= 5)]
print(f"\ntop decile n={len(top)} converters={len(tp)} false positives={len(fp)} ({len(fp)/len(top):.1%})")
print(f"buyers in bottom half (deciles 6-10): {len(missed)} of {int(y.sum())} = {len(missed)/y.sum():.1%}")

def prof(g):
    return pd.Series({"n": len(g), "premium_med": g.prem.median(), "edu_mean": g.edu.mean(),
                      "age_mean": g.age.mean(), "credit_mean": g.credit.mean(),
                      "share_2017_18": (g.era == "2017-18").mean(), "pred_mean": g.p.mean()})
comp = pd.DataFrame({"top-decile buyers": prof(tp), "top-decile false positives": prof(fp),
                     "missed buyers (dec 6-10)": prof(missed), "captured buyers (dec 1-5)": prof(captured),
                     "all quotes": prof(d)}).T
comp.to_csv(OUT / "error_profiles.csv")
print("\n=== failure-mode profiles ===")
print(comp.round(3).to_string())

# ---- 3. calibration inside each era ----
rows = []
for e, g in d.groupby("era"):
    gg = g.assign(b=pd.qcut(g.p, 5, labels=False))
    for b, h in gg.groupby("b"):
        rows.append(dict(era=e, bin=int(b) + 1, n=len(h), pred=h.p.mean(), obs=h.y.mean()))
cal = pd.DataFrame(rows)
cal.to_csv(OUT / "error_calibration_era.csv", index=False)
print("\n=== calibration by era (5 bins) ===")
print(cal.round(4).to_string(index=False))

# ---- 4. cost of the misses, in contacts ----
rows = []
for k in [1, 2, 3, 5]:
    g = d[d.dec <= k]
    rows.append(dict(deciles=k, quotes=len(g), buyers=int(g.y.sum()),
                     capture=g.y.sum() / y.sum(), precision=g.y.mean(),
                     lift=g.y.mean() / BASE, quotes_per_buyer=len(g) / g.y.sum()))
work = pd.DataFrame(rows)
work.to_csv(OUT / "error_workload.csv", index=False)
print("\n=== workload view ===")
print(work.round(4).to_string(index=False))
print(f"\nrandom order needs {1/BASE:.2f} quotes per buyer; top decile needs {len(top)/len(tp):.2f}")
json.dump({"auc_rank_repeat0": float(roc_auc_score(y, s)),
           "fp_top_decile": int(len(fp)), "fp_share": float(len(fp) / len(top)),
           "missed_bottom_half": int(len(missed)),
           "missed_share": float(len(missed) / y.sum())},
          open(OUT / "error_headline.json", "w"), indent=2)
