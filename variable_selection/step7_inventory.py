"""Step 7: Variable inventory. One row per variable, every decision with its reason.

Merges steps 1-6. Decision rules (fixed in advance):
  DROP (step 2)  removed in cleaning: ID, constant, leakage or exact copy
  KEEP           in the set chosen by the one-standard-error rule (step 6)
  DROP (no signal)          no univariate signal (step 3) AND not stable in the model (step 4)
  DROP (adds nothing)       some signal, but the smaller chosen set is as good (step 6)
Output: outputs/variable_inventory.csv and outputs/variable_inventory.md
"""
import pandas as pd

from variable_selection.vs_common import OUT

cand = pd.read_csv(OUT / "step1_candidates.csv")
clean = pd.read_csv(OUT / "step2_cleaning_log.csv")
uni = pd.read_csv(OUT / "step3_univariate.csv")
grp = pd.read_csv(OUT / "step4_group_importance.csv")
biz = pd.read_csv(OUT / "step5_business_review.csv")
chosen = set(pd.read_csv(OUT / "step6_chosen_features.csv").feature)

inv = (cand.merge(uni[["feature", "auc_all", "auc_2015_16", "auc_2017_18", "iv_all", "iv_band", "signal_somewhere"]],
                  on="feature", how="left")
       .merge(grp[["group", "mean_drop", "positive_fits", "stable", "drop_2015_16", "drop_2017_18"]], on="group", how="left")
       .merge(biz[["feature", "direction_2015_16", "direction_2017_18", "agrees_with_hypothesis", "regulatory_flag"]],
              on="feature", how="left"))


def decide(r):
    if r.feature in chosen:
        return "KEEP", "in the smallest set within one standard error of the best (step 6)"
    if not r.signal_somewhere and not r.stable:
        return "DROP", "no signal alone (step 3) and not stable in the model (step 4)"
    return "DROP", "has some signal, but the chosen smaller set does as well (step 6)"


inv[["decision", "reason"]] = inv.apply(lambda r: pd.Series(decide(r)), axis=1)
raw_drops = clean.rename(columns={"column": "feature", "evidence": "reason"})
raw_drops["theme"] = "Raw column"; raw_drops["decision"] = "DROP (cleaning)"
inv = pd.concat([inv, raw_drops[["feature", "theme", "decision", "reason"]]], ignore_index=True)
inv["regulatory_flag"] = inv["regulatory_flag"].fillna("")
inv.to_csv(OUT / "variable_inventory.csv", index=False)

cols = ["feature", "theme", "hypothesis", "expected_direction", "auc_2015_16", "auc_2017_18", "mean_drop",
        "positive_fits", "direction_2015_16", "direction_2017_18", "regulatory_flag", "decision", "reason"]
md = inv[cols].copy()
for c in ["auc_2015_16", "auc_2017_18"]:
    md[c] = md[c].round(3)
md["mean_drop"] = md["mean_drop"].round(4)
md = md.fillna("").sort_values(["decision", "mean_drop"], ascending=[False, False])
with open(OUT / "variable_inventory.md", "w", encoding="utf-8") as fh:
    fh.write("# Variable inventory\n\n")
    fh.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
    for _, r in md.iterrows():
        fh.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
print(inv.decision.value_counts().to_string())
print("\nKEEP:", inv.loc[inv.decision == "KEEP", "feature"].tolist())
