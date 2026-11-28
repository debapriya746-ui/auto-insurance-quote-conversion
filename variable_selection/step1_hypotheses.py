"""Step 1: Hypotheses first.

Professional practice: every candidate variable must answer a business question.
We list each candidate with its theme, hypothesis and expected direction, build it,
and also list every RAW column so nothing is silently ignored.
Output: outputs/step1_candidates.csv, outputs/step1_raw_columns.csv
"""
import pandas as pd

from variable_selection.vs_common import CANDIDATES, OUT, is_cat, load_features, load_raw

X, y, H, lab, hp = load_features()
cand = pd.DataFrame(CANDIDATES, columns=["feature", "group", "theme", "hypothesis", "expected_direction"])
cand["dtype"] = ["categorical" if is_cat(X[f]) else "numeric" for f in cand.feature]
cand["missing_share"] = [round(X[f].isna().mean(), 4) for f in cand.feature]
cand.to_csv(OUT / "step1_candidates.csv", index=False)

lab_raw, hp_raw, drv, veh = load_raw()
used = {
    "QUOTED_AMT": "LOG_QUOTED_AMT, PRICE_PER_VEHICLE", "ZIP_CD": "ZIP3 (full ZIP too sparse)",
    "QUOTE_DT": "QUOTE_YEAR, ERA_2017, QUOTE_MONTH", "DRIVER_AGE": "AGE_MEAN/MIN/MAX",
    "HIGH_EDU_IND": "EDU_SHARE", "MARITAL_STATUS": "MARRIED_SHARE", "GENDER": "MALE_SHARE",
    "LIVING_STATUS": "OWNER_SHARE, DEPENDENT_CNT", "SAFETY_RATING": "SAFETY_RATING_MEAN",
    "ACCIDENT_FREE_YRS": "ACCIDENT_FREE_MIN", "COMMUTE_MILES_DAILY": "COMMUTE_MEAN",
    "TELEMATICS_OPT_IN": "TELEMATICS_SHARE", "VEHICLE_AGE": "VEH_AGE_MEAN/MAX",
    "ANNUAL_MILEAGE": "MILEAGE_MEAN", "SAFETY_FEATURE_SCORE": "VEH_SAFETY_MEAN",
    "ANTI_THEFT_IND": "ANTI_THEFT_SHARE", "GARAGE_IND": "GARAGE_SHARE",
    "OWNERSHIP_TYPE": "FINANCED_SHARE", "MAKE_MODEL": "PRIMARY_MAKE (make of car 1)",
    "NUM_LOANED_VEH": "FINANCED_SHARE (from vehicle rows)", "NUM_LEASED_VEH": "FINANCED_SHARE (from vehicle rows)",
    "NUM_OWNED_VEH": "TOTAL_NUM_VEH", "CAR_NO": "identifies car 1 for PRIMARY_MAKE",
    "COLOR": "not used: no business hypothesis for car colour",
}
rows = []
for table, df in [("policies", lab_raw), ("drivers", drv), ("vehicles", veh)]:
    for c in df.columns:
        if c in ("POLICY_ID", "CONVERT_IND", "SOURCE"):
            continue
        direct = c in set(cand.feature)
        rows.append((table, c, "candidate as is" if direct else used.get(c, "decided in step 2")))
raw = pd.DataFrame(rows, columns=["table", "raw_column", "how_used"]).drop_duplicates(["table", "raw_column"])
raw.to_csv(OUT / "step1_raw_columns.csv", index=False)

print(f"{len(cand)} candidate variables in {cand.group.nunique()} groups and {cand.theme.nunique()} themes")
print(cand.groupby("theme").feature.count().to_string())
print("\nRaw columns still to decide in step 2:")
print(raw[raw.how_used == "decided in step 2"].to_string(index=False))
