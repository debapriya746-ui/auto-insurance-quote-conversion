"""Step 10: 4-model blend on the 16 kept features + era-split price/education.

Members (same recipe as the old blend):
  cb      CatBoost, fixed CB_PARAMS
  cb_era  one CatBoost per era (2015-16, 2017-18)
  xgb     team XGBoost pipeline (TUNED params; ZIP3 frequency-encoded, other categories one-hot)
  ebm     team EBM settings (interactions=10). The era-split columns give EBM the price x era and
          education x era effects as additive terms.
Blend: equal-weight rank average.

Part A - evaluation on the frozen 5x3 folds (seed 2026), paired with the old 4-model blend's saved OOFs.
Part B - submission: 10-fold models (each trained on 90%), holdout predictions averaged per member, rank-blended.
Outputs: outputs/step10_*.npy, outputs/step10_blend_eval.csv, ../submissions/submission_blend16_era.csv
"""
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from interpret.glassbox import ExplainableBoostingClassifier
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments import newmodel_common as nc  # noqa: E402
from experiments.option2_encoding_xgboost import TUNED, _build_pipeline  # noqa: E402
from variable_selection.vs_common import CB_PARAMS, OUT, ROOT, SEED, cats_in, folds, load_features

EBM_PARAMS = dict(interactions=10, outer_bags=8, max_bins=256, learning_rate=0.015,
                  min_samples_leaf=4, random_state=SEED, n_jobs=-1)

# ---------------- features ----------------
X, y, H, lab, hp = load_features()
X, H = X.reset_index(drop=True), H.reset_index(drop=True)
KEPT = pd.read_csv(OUT / "step6_chosen_features.csv").feature.tolist()
for F in (X, H):
    F["LOG_PRICE_PRE2017"] = F.LOG_QUOTED_AMT.where(F.ERA_2017 == 0)
    F["LOG_PRICE_POST2017"] = F.LOG_QUOTED_AMT.where(F.ERA_2017 == 1)
    F["EDU_PRE2017"] = F.EDU_SHARE.where(F.ERA_2017 == 0)
    F["EDU_POST2017"] = F.EDU_SHARE.where(F.ERA_2017 == 1)
FEATS = KEPT + ["LOG_PRICE_PRE2017", "LOG_PRICE_POST2017", "EDU_PRE2017", "EDU_POST2017"]
CAT = cats_in(FEATS)
NUM = [c for c in FEATS if c not in CAT]
ERA_FEATS = [c for c in FEATS if c != "ERA_2017"]
X, H = X[FEATS], H[FEATS]
print(f"{len(FEATS)} features; categorical: {CAT}", flush=True)


# ---------------- members ----------------
def fit_predict(tr_X, tr_y, te_Xs):
    """Fit all 4 members on (tr_X, tr_y); return {member: [pred for each frame in te_Xs]}."""
    out = {}
    m = CatBoostClassifier(cat_features=CAT, **CB_PARAMS).fit(Pool(tr_X, tr_y, cat_features=CAT))
    out["cb"] = [m.predict_proba(Pool(t, cat_features=CAT))[:, 1] for t in te_Xs]
    preds = [np.zeros(len(t)) for t in te_Xs]
    ec = cats_in(ERA_FEATS)
    for e in (0, 1):
        s = (tr_X.ERA_2017 == e).to_numpy()
        me = CatBoostClassifier(cat_features=ec, **CB_PARAMS).fit(Pool(tr_X.loc[s, ERA_FEATS], tr_y[s], cat_features=ec))
        for p, t in zip(preds, te_Xs):
            k = (t.ERA_2017 == e).to_numpy()
            if k.any():
                p[k] = me.predict_proba(Pool(t.loc[k, ERA_FEATS], cat_features=ec))[:, 1]
    out["cb_era"] = preds
    xg = _build_pipeline(FEATS, ["ZIP3"], [c for c in CAT if c != "ZIP3"], NUM, "frequency", TUNED)
    xg.set_params(xgb__random_state=SEED).fit(tr_X, tr_y)
    out["xgb"] = [xg.predict_proba(t)[:, 1] for t in te_Xs]
    types = ["nominal" if c in CAT else "continuous" for c in FEATS]
    eb = ExplainableBoostingClassifier(feature_types=types, **EBM_PARAMS).fit(tr_X, tr_y)
    out["ebm"] = [eb.predict_proba(t)[:, 1] for t in te_Xs]
    return out


MEMBERS = ["cb", "cb_era", "xgb", "ebm"]


def rank_blend(preds):
    return sum(rankdata(p) / len(p) for p in preds)


# ======================= Part A: evaluation on frozen 5x3 folds =======================
fl = folds(y)
old_fl = nc.folds(y)
assert all((a[3] == b[3]).all() for a, b in zip(fl, old_fl)), "fold mismatch with the team harness"
oof = {m: np.full((3, len(y)), np.nan) for m in MEMBERS}
t0 = time.time()
for r, f, tr, va in fl:
    p = fit_predict(X.iloc[tr], y[tr], [X.iloc[va]])
    for m in MEMBERS:
        oof[m][r, va] = p[m][0]
    print(f"eval rep {r} fold {f} done ({time.time() - t0:.0f}s)", flush=True)
for m in MEMBERS:
    np.save(OUT / f"step10_oof_{m}.npy", oof[m])

# old 4-model blend (saved OOFs, same folds)
SCR = "C:/Users/HP/AppData/Local/Temp/claude/3ee35bb0dd0af9b1/af7cbcd1-bfa2-4971-9532-08eb0aed579d/scratchpad/"
old = [np.load(SCR + "oof_cb_dedup.npy"), np.load(SCR + "oof_cb_era.npy"), nc.load_oof("xgb_f"), nc.load_oof("ebm")]


def fold_aucs(per_fold_score):
    return np.array([roc_auc_score(y[va], per_fold_score(r, va)) for r, f, tr, va in fl])


def blend_fold(arrs):
    return lambda r, va: rank_blend([a[r, va] for a in arrs])


scores = {m: fold_aucs(lambda r, va, m=m: oof[m][r, va]) for m in MEMBERS}
scores["new_blend"] = fold_aucs(blend_fold([oof[m] for m in MEMBERS]))
scores["old_blend"] = fold_aucs(blend_fold(old))
scores["old_cb"] = fold_aucs(lambda r, va: old[0][r, va])
res = pd.DataFrame(scores)
res.to_csv(OUT / "step10_blend_by_fold.csv", index=False)


def paired(a, b):
    d = res[a] - res[b]
    return dict(diff=d.mean(), sd=d.std(ddof=1), wins=int((d > 0).sum()), passes=bool(d.mean() > d.std(ddof=1)))


summ = pd.DataFrame({"mean_auc": res.mean(), "sd": res.std(ddof=1)})
print(summ.round(4).to_string(), flush=True)
cmp = pd.DataFrame({k: paired(*k.split(" vs ")) for k in
                    ["new_blend vs old_blend", "new_blend vs cb", "old_blend vs old_cb", "cb vs old_cb"]}).T
print(cmp.round(4).to_string(), flush=True)
summ.to_csv(OUT / "step10_blend_eval.csv")
cmp.to_csv(OUT / "step10_blend_paired.csv")
print("member correlation (Spearman, repeat 0):")
print(pd.DataFrame({m: oof[m][0] for m in MEMBERS}).corr(method="spearman").round(3).to_string(), flush=True)

# ======================= Part B: 10-fold submission =======================
hold = {m: [] for m in MEMBERS}
t0 = time.time()
for i, (tr, va) in enumerate(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y)):
    p = fit_predict(X.iloc[tr], y[tr], [H])
    for m in MEMBERS:
        hold[m].append(p[m][0])
    print(f"submission fold {i} done ({time.time() - t0:.0f}s)", flush=True)
avg = {m: np.mean(hold[m], axis=0) for m in MEMBERS}
final = rank_blend([avg[m] for m in MEMBERS]) / len(MEMBERS)
sub = pd.DataFrame({"POLICY_ID": hp.POLICY_ID.values, "CONVERT_IND_PRED": final})
path = ROOT / "submissions" / "submission_blend16_era.csv"
sub.to_csv(path, index=False)
pd.DataFrame(avg).assign(POLICY_ID=hp.POLICY_ID.values).to_csv(OUT / "step10_holdout_member_preds.csv", index=False)
print(f"saved {path} ({len(sub)} rows)", flush=True)
