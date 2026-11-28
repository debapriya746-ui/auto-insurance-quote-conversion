"""Option 43: teammate's vehicle-MIX features, tested as ONE pre-registered block.

Teammate's best (0.72496 LB) = CB/XGB/EBM like ours, but with features we never had:
the make COMPOSITION of all cars (we keep only primary + modal make) and vehicle age
split by ownership type (we pool age across all cars). Block (fixed before running,
label-free, each value computed from the policy's own vehicle rows only):
  MAKE_SHARE_<make>      share of the policy's vehicles of each of the 19 makes
  VEH_CNT_<own>          actual count of owned / loaned / leased vehicles (vehicle table)
  VEH_AGE_<own>_MEAN     mean VEHICLE_AGE within owned / loaned / leased (NaN if none)
  PRICE_PER_VEH          QUOTED_AMT / actual vehicle count
Added to all three blend members (same protocols as their saved no-block OOFs).
PASS rule: CB+EBM+XGB equal-weight rank blend WITH block beats the saved blend
WITHOUT on the 15 frozen folds by > 1 SD of paired diffs. Secondary: original
train -> validation split. Info only: teammate's 53/33/14 weights vs equal.
"""

from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.metrics import roc_auc_score

from experiments import newmodel_common as nc
from experiments.option39_ebm import DROP, make_ebm
from experiments.option41_year_price_features import fit_cb, rk
from models.generate_three_model_blend import xgb_frames, xgb_model

OWN = ["owned", "loaned", "leased"]


def vehicle_mix(policy_ids, vehicles, quoted):
    v = vehicles.copy()
    v["POLICY_ID"] = v["POLICY_ID"].astype(str)
    v["MAKE"] = v["MAKE_MODEL"].fillna("").astype(str).str.split(":", n=1).str[0].str.strip()
    ids = pd.Index(policy_ids)
    n = v.groupby("POLICY_ID").size().reindex(ids)
    share = pd.crosstab(v["POLICY_ID"], v["MAKE"]).reindex(ids).fillna(0).div(n, axis=0)
    share.columns = [f"MAKE_SHARE_{re.sub(r'[^A-Z0-9]+', '_', c.upper())}" for c in share.columns]
    cnt = pd.crosstab(v["POLICY_ID"], v["OWNERSHIP_TYPE"]).reindex(columns=OWN, fill_value=0).reindex(ids).fillna(0)
    cnt.columns = [f"VEH_CNT_{c.upper()}" for c in cnt.columns]
    age = v.pivot_table(index="POLICY_ID", columns="OWNERSHIP_TYPE", values="VEHICLE_AGE", aggfunc="mean")
    age = age.reindex(columns=OWN).reindex(ids)
    age.columns = [f"VEH_AGE_{c.upper()}_MEAN" for c in age.columns]
    B = pd.concat([share, cnt, age], axis=1)
    B["PRICE_PER_VEH"] = pd.to_numeric(pd.Series(quoted), errors="coerce").to_numpy() / n.to_numpy()
    return B.reset_index(drop=True)


def build_block(D):
    B = vehicle_mix(D["ids"], D["vehicles"], D["X"]["QUOTED_AMT"])
    H = vehicle_mix(D["hold_ids"], D["hold_vehicles"], D["H"]["QUOTED_AMT"])
    H = H.reindex(columns=B.columns, fill_value=0.0)
    return B, H


def main():
    D = nc.load()
    y, cat, fl = D["y"], D["cat"], nc.folds(D["y"])
    B, _ = build_block(D)
    NEW = B.columns.tolist()
    n_tr = len(nc.read("train_policy"))
    Xc = pd.concat([D["X"], B], axis=1)
    Xe = Xc.drop(columns=DROP)
    ecat = [c for c in cat if c not in DROP]
    Xx0, _, xcat, xhigh, xnum0 = xgb_frames()
    Xx, xnum = pd.concat([Xx0, B], axis=1), xnum0 + NEW
    print(f"block: {len(NEW)} features -> CB {Xc.shape[1]}, EBM {Xe.shape[1]}, XGB {Xx.shape[1]}", flush=True)
    print(B.describe().T[["mean", "min", "max"]].round(3).to_string(), flush=True)

    oof = {k: np.full((nc.N_REPEATS, len(y)), np.nan) for k in ["cb_v", "ebm_v", "xgb_v"]}
    for r, f, tr, va in fl:
        t0 = time.time()
        oof["cb_v"][r, va] = fit_cb(Xc, y, cat, tr, f).predict_proba(Pool(Xc.iloc[va], cat_features=cat))[:, 1]
        oof["ebm_v"][r, va] = make_ebm(Xe, ecat).fit(Xe.iloc[tr], y[tr]).predict_proba(Xe.iloc[va])[:, 1]
        oof["xgb_v"][r, va] = xgb_model(Xx, xcat, xhigh, xnum, nc.SEED).fit(Xx.iloc[tr], y[tr]).predict_proba(Xx.iloc[va])[:, 1]
        print(f"  r{r} f{f} done ({time.time() - t0:.0f}s)", flush=True)
    for k, v in oof.items():
        nc.save_oof(k, v)

    old = {"cb": nc.load_oof("baseline"), "ebm": nc.load_oof("ebm"), "xgb": nc.load_oof("xgb")}
    fa = lambda o: np.array([roc_auc_score(y[va], o[r, va]) for r, _, _, va in fl])
    wblend = lambda c, e, x, w=(1, 1, 1): np.vstack([w[0] * rk(c[k]) + w[1] * rk(e[k]) + w[2] * rk(x[k])
                                                    for k in range(nc.N_REPEATS)])
    res = {}
    for name, new, base in [("CatBoost", oof["cb_v"], old["cb"]), ("EBM", oof["ebm_v"], old["ebm"]),
                            ("XGBoost", oof["xgb_v"], old["xgb"]),
                            ("3-blend", wblend(oof["cb_v"], oof["ebm_v"], oof["xgb_v"]),
                             wblend(old["cb"], old["ebm"], old["xgb"]))]:
        d = fa(new) - fa(base)
        res[name] = dict(with_block=float(fa(new).mean()), without=float(fa(base).mean()),
                         diff=float(d.mean()), sd=float(d.std(ddof=1)), wins=int((d > 0).sum()))
        tag = ("  -> PASS" if d.mean() > d.std(ddof=1) else "  -> fail") if name == "3-blend" else ""
        print(f"{name:9s} with {fa(new).mean():.4f} | without {fa(base).mean():.4f} | diff {d.mean():+.4f} "
              f"(SD {d.std(ddof=1):.4f}, wins {(d > 0).sum()}/15){tag}", flush=True)

    tm = (0.53, 0.14, 0.33)  # teammate: CB 53%, EBM 14%, XGB 33%
    for lbl, c, e, x in [("without block", old["cb"], old["ebm"], old["xgb"]),
                         ("with block", oof["cb_v"], oof["ebm_v"], oof["xgb_v"])]:
        eq, w = fa(wblend(c, e, x)), fa(wblend(c, e, x, tm))
        print(f"(info) {lbl}: equal {eq.mean():.4f} vs teammate 53/14/33 {w.mean():.4f} "
              f"(diff {np.mean(w - eq):+.4f}, wins {(w > eq).sum()}/15)", flush=True)

    tr, va = np.arange(n_tr), np.arange(n_tr, len(y))
    sec = {}
    for label, (C, E, Xg, num) in {"without": (D["X"], D["X"].drop(columns=DROP), Xx0, xnum0),
                                   "with": (Xc, Xe, Xx, xnum)}.items():
        pc = fit_cb(C, y, cat, tr, 0).predict_proba(Pool(C.iloc[va], cat_features=cat))[:, 1]
        pe = make_ebm(E, ecat).fit(E.iloc[tr], y[tr]).predict_proba(E.iloc[va])[:, 1]
        px = xgb_model(Xg, xcat, xhigh, num, nc.SEED).fit(Xg.iloc[tr], y[tr]).predict_proba(Xg.iloc[va])[:, 1]
        sec[label] = float(roc_auc_score(y[va], rk(pc) + rk(pe) + rk(px)))
    print(f"secondary (train -> validation) 3-blend AUC: without {sec['without']:.4f} | with {sec['with']:.4f} "
          f"| diff {sec['with'] - sec['without']:+.4f}", flush=True)
    res["secondary_validation"] = sec
    json.dump(res, open(nc.OOF_DIR / "vehicle_mix_block_results.json", "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
