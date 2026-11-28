"""Step 3: One variable at a time, overall and within each era.

For each candidate:
  - out-of-fold AUC of a smoothed target-mean encoding (numeric -> 10 quantile bins).
    Works for non-monotonic shapes (e.g. age peaking mid-life).
  - Information Value (IV), the actuarial standard: <0.02 none, 0.02-0.1 weak,
    0.1-0.3 medium, >0.3 strong.
  - a NOISE LEVEL: the same AUC computed after shuffling the target 10 times.
    A variable shows signal only if it beats the largest shuffled AUC.
Univariate results are information only. Nothing is dropped here, because a variable
can matter only in combination with others. Step 4 decides.
Output: outputs/step3_univariate.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from variable_selection.vs_common import OUT, SEED, is_cat, load_features

X, y, H, lab, hp = load_features()
kept = pd.read_csv(OUT / "step2_kept.csv").feature.tolist()
era = X["ERA_2017"].to_numpy()
rng = np.random.default_rng(SEED)


def bins(s):
    if is_cat(s):
        return s.astype(str).to_numpy()
    q = pd.qcut(s.rank(method="first"), 10, labels=False) if s.nunique() > 10 else s
    return pd.Series(q).astype(str).where(s.notna().to_numpy(), "MISSING").to_numpy()


def oof_auc(b, t, k=30):
    out = np.zeros(len(t)); p = t.mean()
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(b, t):
        g = pd.DataFrame({"b": b[tr], "t": t[tr]}).groupby("b").t.agg(["sum", "count"])
        enc = (g["sum"] + k * p) / (g["count"] + k)
        out[va] = pd.Series(b[va]).map(enc).fillna(p).to_numpy()
    return roc_auc_score(t, out)


def iv(b, t):
    d = pd.DataFrame({"b": b, "t": t}).groupby("b").t.agg(["sum", "count"])
    good = (d["count"] - d["sum"] + 0.5) / (len(t) - t.sum()); bad = (d["sum"] + 0.5) / t.sum()
    return float(((bad - good) * np.log(bad / good)).sum())


rows = []
for f in kept:
    b = bins(X[f]); rec = {"feature": f}
    for name, m in [("all", np.ones(len(y), bool)), ("2015_16", era == 0), ("2017_18", era == 1)]:
        if f in ("ERA_2017", "QUOTE_YEAR") and name != "all":
            rec[f"auc_{name}"] = rec[f"noise_{name}"] = rec[f"iv_{name}"] = np.nan
            continue
        bb, tt = b[m], y[m]
        rec[f"auc_{name}"] = oof_auc(bb, tt)
        rec[f"noise_{name}"] = max(oof_auc(bb, rng.permutation(tt)) for _ in range(10))
        rec[f"iv_{name}"] = iv(bb, tt)
    sig = [rec[f"auc_{n}"] > rec[f"noise_{n}"] for n in ("all", "2015_16", "2017_18") if not np.isnan(rec[f"auc_{n}"])]
    rec["signal_somewhere"] = any(sig)
    rows.append(rec)
    print(f"{f:20s} AUC all {rec['auc_all']:.3f} | 15-16 {rec['auc_2015_16']:.3f} | 17-18 {rec['auc_2017_18']:.3f} "
          f"| noise {rec['noise_all']:.3f} | IV {rec['iv_all']:.3f} | signal {rec['signal_somewhere']}", flush=True)

res = pd.DataFrame(rows)
res["iv_band"] = pd.cut(res.iv_all, [-1, 0.02, 0.1, 0.3, 99], labels=["none", "weak", "medium", "strong"])
res["era_shift"] = (res.auc_2017_18 - res.auc_2015_16).round(3)
res.sort_values("auc_all", ascending=False).to_csv(OUT / "step3_univariate.csv", index=False)
print("\nNo signal in any era:", res.loc[~res.signal_somewhere, "feature"].tolist())
print("Largest era shifts:")
print(res.dropna(subset=["era_shift"]).reindex(res.era_shift.abs().sort_values(ascending=False).index)
      [["feature", "auc_2015_16", "auc_2017_18", "era_shift"]].head(6).round(3).to_string(index=False))
