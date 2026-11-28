"""Step 2: Clean before measuring importance.

Checks, each with evidence:
  a) constant columns and ID columns
  b) leakage: fields not available at quote time or only in training
  c) exact or derived copies of another column
  d) candidates with too many missing values or almost no variation
  e) near-duplicate candidates (|correlation| > 0.90): keep the one listed first
  f) drift between labeled data and holdout (Population Stability Index, PSI)
Output: outputs/step2_cleaning_log.csv, outputs/step2_drift.csv, outputs/step2_kept.csv
"""
import numpy as np
import pandas as pd

from variable_selection.vs_common import CANDIDATES, OUT, is_cat, load_features, load_raw

lab, hp, drv, veh = load_raw()
X, y, H, _, _ = load_features()
log = []


def note(column, decision, evidence):
    log.append((column, decision, evidence))
    print(f"{column:22s} {decision:8s} {evidence}")


# a) constant / ID
note("SPLIT_FLAG", "DROP", f"constant: values {lab.SPLIT_FLAG.unique().tolist()} in labeled and holdout")
note("POLICY_ID", "DROP", "identifier, no meaning")

# b) leakage
has_note = lab.CALL_NOTE.notna()
in_hold = "CALL_NOTE" in hp.columns
tr = (lab.SOURCE == "train") & lab.CREDIT_SCORE.notna()
rule = (has_note[tr] == (lab.CREDIT_SCORE[tr] >= 600)).mean()
note("CALL_NOTE", "DROP", f"in holdout={in_hold}; in validation={lab.CALL_NOTE[lab.SOURCE == 'validation'].notna().any()}; "
     f"written after the quote (explains why not bound); present exactly when CREDIT_SCORE>=600 in {rule:.1%} of training rows")

# c) derived copies
def exact(a, b, factor, tol):
    m = a.notna() & b.notna()
    return float((np.abs(a[m] - factor * b[m]) <= tol).mean())

note("MONTHLY_PREMIUM", "DROP", f"= QUOTED_AMT / 12 in {exact(lab.MONTHLY_PREMIUM, lab.QUOTED_AMT, 1/12, 0.01):.1%} of rows")
note("CREDIT_SCORE_SCALED", "DROP", f"= CREDIT_SCORE / 100 in {exact(lab.CREDIT_SCORE_SCALED, lab.CREDIT_SCORE, 0.01, 0.001):.1%} of rows")
note("SAFETY_SCORE_ADJ", "DROP", f"= 1.25 x SAFETY_RATING in {exact(drv.SAFETY_SCORE_ADJ, drv.SAFETY_RATING, 1.25, 0.001):.1%} of rows")
note("DRIVER_AGE_MONTHS", "DROP", f"= 12 x DRIVER_AGE in {exact(drv.DRIVER_AGE_MONTHS, drv.DRIVER_AGE, 12, 0):.1%} of rows")
note("VEHICLE_AGE_MONTHS", "DROP", f"= 12 x VEHICLE_AGE in {exact(veh.VEHICLE_AGE_MONTHS, veh.VEHICLE_AGE, 12, 0):.1%} of rows")
r = veh[["DEPRECIATION_FACTOR", "VEHICLE_AGE"]].corr().iloc[0, 1]
note("DEPRECIATION_FACTOR", "DROP", f"correlation with VEHICLE_AGE = {r:.3f} (age-based formula)")

# d) missing values and variation of each candidate
kept = [f for f, *_ in CANDIDATES]
for f in list(kept):
    miss = X[f].isna().mean()
    top = X[f].value_counts(normalize=True, dropna=False).iloc[0]
    if miss > 0.5 or top > 0.99:
        note(f, "DROP", f"missing {miss:.1%}, most common value covers {top:.1%}")
        kept.remove(f)

# e) near-duplicates among numeric candidates
num = [f for f in kept if not is_cat(X[f])]
corr = X[num].corr().abs()
order = {f: i for i, (f, *_) in enumerate(CANDIDATES)}
for i, a in enumerate(num):
    for b in num[i + 1:]:
        if a in kept and b in kept and corr.loc[a, b] > 0.90:
            drop = b if order[b] > order[a] else a
            keep = a if drop == b else b
            note(drop, "DROP", f"|corr| with {keep} = {corr.loc[a, b]:.3f}; keep the one with the primary hypothesis")
            kept.remove(drop)
print("\nHighest remaining numeric correlations (for information):")
c2 = X[[f for f in num if f in kept]].corr().abs().where(lambda m: np.triu(np.ones(m.shape, bool), 1)).stack()
print(c2.sort_values(ascending=False).head(6).round(3).to_string())

# f) drift labeled vs holdout (PSI). PSI < 0.10 stable, 0.10-0.25 watch, > 0.25 shifted.
def psi(a, b):
    if is_cat(a):
        p = a.value_counts(normalize=True); q = b.value_counts(normalize=True)
    else:
        edges = np.unique(np.nanquantile(a, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        p = pd.cut(a, edges).value_counts(normalize=True); q = pd.cut(b, edges).value_counts(normalize=True)
    idx = p.index.union(q.index)
    p = p.reindex(idx).fillna(0) + 1e-4; q = q.reindex(idx).fillna(0) + 1e-4
    return float(((p - q) * np.log(p / q)).sum())

drift = pd.DataFrame([(f, psi(X[f], H[f])) for f in kept], columns=["feature", "psi"]).sort_values("psi", ascending=False)
drift["status"] = pd.cut(drift.psi, [-1, 0.10, 0.25, 99], labels=["stable", "watch", "shifted"])
drift.to_csv(OUT / "step2_drift.csv", index=False)
print("\nDrift labeled vs holdout (top 5 PSI):")
print(drift.head().round(4).to_string(index=False))

pd.DataFrame(log, columns=["column", "decision", "evidence"]).to_csv(OUT / "step2_cleaning_log.csv", index=False)
pd.Series(kept, name="feature").to_csv(OUT / "step2_kept.csv", index=False)
print(f"\nKept {len(kept)} of {len(CANDIDATES)} candidates for step 3.")
