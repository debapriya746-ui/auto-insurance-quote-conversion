"""Option 45: the ONLY defensible way to use the train-only CALL_NOTE field.

callnote_audit.py shows CALL_NOTE is templated synthetic text whose objection
phrases are deterministic renderings of columns that are ALSO in holdout:

  lienholder/leasing  <->  NUM_LOANED_VEH + NUM_LEASED_VEH > 0   (0 violations)
  multiple drivers    <->  NUM_DRIVERS >= 3                      (0 violations)
  CAT zone / storm    <->  CAT_ZONE >= 4                         (0 violations)
  package too low/high<->  COV_PKG_TYPE in {Low, High}           (0 violations)
  price "$X too steep"<->  the $ amount IS QUOTED_AMT        (7889/7889 exact)

So a learned text model, or an OOF "objection proxy" classifier fit on structured
features, cannot transfer any information to holdout: it would only re-derive
thresholds on columns the model already has. What CALL_NOTE legitimately gives us
is the generator's own thresholds. This block encodes them EXPLICITLY and tests
whether stating them helps a depth-4 CatBoost that would otherwise have to find
each split itself.

Block (fixed before running; label-free, computed from the policy table only, so
labeled rows and holdout are built identically):
  F1 OBJ_LIEN_LEASE   (NUM_LOANED_VEH + NUM_LEASED_VEH) > 0
  F2 OBJ_MULTI_DRIVER NUM_DRIVERS >= 3
  F3 OBJ_CAT_ZONE     CAT_ZONE >= 4
  F4 OBJ_PKG_EDGE     COV_PKG_TYPE in {Low, High}   (Medium never triggers one)
  F5 OBJ_COUNT        F1 + F2 + F3 + F4  (how many objections the note could raise)

NOTE on what is deliberately NOT used: CALL_NOTE presence/absence correlates with
conversion (0.1244 vs 0.0840) but the column does not exist in holdout, and its
missingness is itself driven by COV_PKG_TYPE and CAT_ZONE. Using it is impossible
and would be redundant anyway.

PRIOR, stated before running: no lift. Each flag is a threshold on a column
already in the feature set, and OBJ_COUNT is their sum. A null result is the
finding, and it is the evidence for the deck: it shows the text was mined, the
mechanism identified, and the redundancy demonstrated rather than assumed.

PASS rule: mean paired per-fold AUC diff vs the saved 'baseline' OOF must exceed
1 SD of those paired diffs over the 15 frozen folds.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from experiments import newmodel_common as nc
from models.generate_tuned_submissions import CATBOOST_TUNED

NEW = ["OBJ_LIEN_LEASE", "OBJ_MULTI_DRIVER", "OBJ_CAT_ZONE", "OBJ_PKG_EDGE", "OBJ_COUNT"]


def objection_block():
    """Generator-threshold flags for labeled rows (train then valid) and holdout."""
    tp, vp, hp = nc.read("train_policy"), nc.read("valid_features"), nc.read("holdout_features")
    A = pd.concat([tp, vp, hp], ignore_index=True)
    num = lambda c: pd.to_numeric(A[c], errors="coerce")
    f1 = ((num("NUM_LOANED_VEH").fillna(0) + num("NUM_LEASED_VEH").fillna(0)) > 0).astype(int)
    f2 = (num("NUM_DRIVERS") >= 3).astype(int)
    f3 = (num("CAT_ZONE") >= 4).astype(int)
    f4 = A["COV_PKG_TYPE"].isin(["Low", "High"]).astype(int)
    B = pd.DataFrame({"OBJ_LIEN_LEASE": f1, "OBJ_MULTI_DRIVER": f2, "OBJ_CAT_ZONE": f3,
                      "OBJ_PKG_EDGE": f4, "OBJ_COUNT": f1 + f2 + f3 + f4})
    n = len(tp) + len(vp)
    return B.iloc[:n].reset_index(drop=True), B.iloc[n:].reset_index(drop=True)


def main():
    D = nc.load()
    y, cat = D["y"], D["cat"]
    Blab, Bhold = objection_block()
    X = pd.concat([D["X"].reset_index(drop=True), Blab], axis=1)
    H = pd.concat([D["H"].reset_index(drop=True), Bhold], axis=1)
    assert len(X) == len(y) and len(H) == len(D["hold_ids"])
    print(f"callnote_rules: {len(y):,} policies, {X.shape[1]} features (+{len(NEW)} new)", flush=True)
    print("block prevalence (labeled):")
    print(Blab.mean().round(4).to_string(), flush=True)

    oof = np.full((nc.N_REPEATS, len(y)), np.nan)
    for r, f, tr, va in nc.folds(y):
        t0 = time.time()
        i_fit, i_es = train_test_split(tr, test_size=0.15, random_state=nc.SEED + f, stratify=y[tr])
        m = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss", eval_metric="AUC",
                               random_seed=nc.SEED, verbose=False, thread_count=-1, od_type="Iter", od_wait=150,
                               **CATBOOST_TUNED)
        m.fit(Pool(X.iloc[i_fit], y[i_fit], cat_features=cat),
              eval_set=Pool(X.iloc[i_es], y[i_es], cat_features=cat), use_best_model=True)
        oof[r, va] = m.predict_proba(Pool(X.iloc[va], cat_features=cat))[:, 1]
        print(f"  r{r} f{f}: AUC {roc_auc_score(y[va], oof[r, va]):.4f}  ({time.time() - t0:.0f}s)", flush=True)

    nc.save_oof("callnote_rules", oof)
    per = [roc_auc_score(y, oof[r]) for r in range(nc.N_REPEATS)]
    print(f"\ncallnote_rules OOF AUC per repeat: {np.round(per, 4).tolist()}  mean {np.mean(per):.4f}")

    base = nc.load_oof("baseline")
    diffs = []
    for r, f, tr, va in nc.folds(y):
        diffs.append(roc_auc_score(y[va], oof[r, va]) - roc_auc_score(y[va], base[r, va]))
    diffs = np.array(diffs)
    sd = diffs.std(ddof=1)
    print(f"paired fold diffs vs baseline: mean {diffs.mean():+.5f}  SD {sd:.5f}  "
          f"wins {int((diffs > 0).sum())}/{len(diffs)}")
    print("VERDICT:", "PASS - keep the block" if diffs.mean() > sd else
          "FAIL - block adds nothing beyond the existing columns (expected; this IS the finding)")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
