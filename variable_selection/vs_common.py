"""Shared code for the fresh, professional variable-selection workflow.

Steps (one script each):
  step1_hypotheses.py   list candidate variables by business theme, with a hypothesis each
  step2_cleaning.py     remove IDs, leakage, exact copies, empty/constant, check drift
  step3_univariate.py   one-variable-at-a-time signal (AUC + information value), per era
  step4_multivariate.py grouped permutation importance inside NESTED cross-validation
  step5_business.py     direction check vs hypothesis + regulatory/fairness flags
  step6_parsimony.py    smallest variable set within one standard error of the best
  step7_inventory.py    final variable inventory table (one row per variable)

Folds: the same 5-fold x 3-repeat split (seed 2026) as the team's model harness,
on train + validation pooled (29,496 quotes), in the same row order.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 2026
CB_PARAMS = dict(iterations=700, depth=4, learning_rate=0.04, l2_leaf_reg=10, random_seed=SEED,
                 verbose=False, allow_writing_files=False, thread_count=-1)


def _read(sub, name):
    return pd.read_csv(ROOT / f"2026-travelers-umc-{sub}" / sub / name)


def load_raw():
    tp = _read("training", "policies_train.csv")
    vp = _read("validation", "policies_validate_features.csv")
    vt = _read("validation", "policies_validate_target.csv")
    vp = vp.merge(vt, on="POLICY_ID", how="left")
    tp["SOURCE"] = "train"
    vp["SOURCE"] = "validation"
    hp = _read("holdout", "policies_holdout_features.csv")
    lab = pd.concat([tp, vp], ignore_index=True)
    drv = pd.concat([_read("training", "drivers_train.csv"), _read("validation", "drivers_validate.csv"),
                     _read("holdout", "drivers_holdout.csv")], ignore_index=True)
    veh = pd.concat([_read("training", "vehicles_train.csv"), _read("validation", "vehicles_validate.csv"),
                     _read("holdout", "vehicles_holdout.csv")], ignore_index=True)
    return lab, hp, drv, veh


# ---------------------------------------------------------------------------
# Candidate variables. Each one exists because of a business hypothesis.
# (feature, group, theme, hypothesis, expected direction)
# ---------------------------------------------------------------------------
CANDIDATES = [
    # PRICE
    ("LOG_QUOTED_AMT", "price", "Price", "Higher premium means less likely to buy", "-"),
    ("PRICE_PER_VEHICLE", "price", "Price", "Premium per car shows how expensive the quote feels", "-"),
    # CUSTOMER PROFILE
    ("CREDIT_SCORE", "credit", "Customer", "Better credit means a more stable buyer", "+"),
    ("PRIOR_CARRIER_GRP", "prior_carrier", "Customer", "Customers leaving some carriers are easier to win", "?"),
    ("PRIOR_CLAIMS_CNT", "claims", "Customer", "More claims raise prices elsewhere, so may switch", "?"),
    ("DISCOUNT_IND", "discount", "Customer", "A discount makes the offer more attractive", "+"),
    ("HOME_POLICY_IND", "home_bundle", "Customer", "Home policy holders bundle, so more likely to buy", "+"),
    ("COV_PKG_TYPE", "coverage", "Customer", "Richer package means higher price, so less likely", "?"),
    # HOUSEHOLD (drivers table)
    ("NUM_DRIVERS", "household_size", "Household", "More drivers means more people must agree", "-"),
    ("AGE_MEAN", "household_age", "Household", "Mid-life households are settled buyers", "?"),
    ("AGE_MIN", "household_age", "Household", "A young driver raises price and hesitation", "+"),
    ("AGE_MAX", "household_age", "Household", "Oldest driver age adds life-stage information", "?"),
    ("EDU_SHARE", "education", "Household", "Educated households compare and decide faster", "+"),
    ("MARRIED_SHARE", "marital", "Household", "Married households are more stable buyers", "+"),
    ("MALE_SHARE", "gender", "Household", "Gender mix, tested only so it can be reported", "?"),
    ("OWNER_SHARE", "living_status", "Household", "Home owners are more stable buyers", "+"),
    ("DEPENDENT_CNT", "living_status", "Household", "Dependents such as teens raise the price", "-"),
    ("SAFETY_RATING_MEAN", "driving_record", "Household", "Safer drivers get better prices", "+"),
    ("ACCIDENT_FREE_MIN", "driving_record", "Household", "The worst driver record drives the price", "+"),
    ("COMMUTE_MEAN", "usage", "Household", "Heavier use means a higher price", "-"),
    ("TELEMATICS_SHARE", "telematics", "Household", "Telematics opt-in shows engagement", "+"),
    # VEHICLE (vehicles table)
    ("TOTAL_NUM_VEH", "fleet_size", "Vehicle", "More cars means a bigger premium", "?"),
    ("VEH_PER_DRIVER", "fleet_size", "Vehicle", "Spare cars per driver change needs", "?"),
    ("VEH_AGE_MEAN", "vehicle_age", "Vehicle", "Older cars need cheaper cover", "?"),
    ("VEH_AGE_MAX", "vehicle_age", "Vehicle", "The oldest car shows the fleet life stage", "?"),
    ("MILEAGE_MEAN", "usage", "Vehicle", "Heavier use means a higher price", "-"),
    ("VEH_SAFETY_MEAN", "vehicle_safety", "Vehicle", "Safer cars need cheaper cover", "+"),
    ("ANTI_THEFT_SHARE", "vehicle_safety", "Vehicle", "Anti-theft devices lower the price", "+"),
    ("GARAGE_SHARE", "vehicle_safety", "Vehicle", "Garaged cars lower the price", "+"),
    ("FINANCED_SHARE", "financing", "Vehicle", "Leased or loaned cars need lender sign-off", "-"),
    ("PRIMARY_MAKE", "vehicle_make", "Vehicle", "Car make reflects customer segment", "?"),
    # Added in the loop-back after step 6b: the vehicles actually listed on the quote
    ("VEH_ROWS", "listed_vehicles", "Vehicle", "Cars actually listed on the quote show real coverage need; "
     "the policy-table count disagrees in about 80% of quotes", "?"),
    ("DRIVER_X_VEH_ROWS_GROUP", "listed_vehicles", "Vehicle", "Household shape: drivers (1-2, 3, 4+) by listed "
     "cars (1-2, 3-4, 5+)", "?"),
    # GEOGRAPHY
    ("STATE_CD", "state", "Geography", "Market competition differs by state", "?"),
    ("CAT_ZONE", "cat_zone", "Geography", "High catastrophe zone means a higher price", "-"),
    ("ZIP3", "zip", "Geography", "Local market region", "?"),
    ("PRIMARY_PARKING", "parking", "Geography", "Street parking means higher risk and price", "?"),
    # BEHAVIOUR / CHANNEL
    ("QUOTE_CHANNEL", "channel", "Behaviour", "Agent quotes convert better than aggregator quotes", "?"),
    ("MULTI_QUOTE_IND", "shopping", "Behaviour", "Multi-quote shoppers are price-driven", "-"),
    ("DAYS_TO_FOLLOWUP", "followup", "Behaviour", "Slow follow-up loses the customer", "-"),
    # TIME
    ("QUOTE_YEAR", "time", "Time", "Market conditions change over the years", "?"),
    ("ERA_2017", "time", "Time", "Market rules changed in 2017", "?"),
    ("QUOTE_MONTH", "season", "Time", "Renewal season affects shopping", "?"),
]
CAT_FEATURES = ["DRIVER_X_VEH_ROWS_GROUP", "PRIOR_CARRIER_GRP", "DISCOUNT_IND", "HOME_POLICY_IND", "COV_PKG_TYPE", "PRIMARY_MAKE",
                "STATE_CD", "ZIP3", "PRIMARY_PARKING", "QUOTE_CHANNEL"]

# Variable groups that are restricted or sensitive in US personal auto (flagged in step 5).
REGULATED = {
    "gender": "Gender: banned as a rating factor in several states (e.g. CA, MA, HI, MI, PA, MT, NC)",
    "marital": "Marital status: restricted in some states; proxy concerns",
    "education": "Education: restricted in several states; strong income and race proxy",
    "credit": "Credit-based insurance score: banned or limited in CA, MA, HI, MI and others",
    "zip": "ZIP code: geographic proxy; redlining and disparate-impact concerns",
    "household_age": "Age: allowed in most states but scrutinised for fairness",
}


def build_features(pol, drv, veh):
    """Build the hypothesis-driven candidates. Uses no target information."""
    p = pol.set_index("POLICY_ID")
    out = pd.DataFrame(index=p.index)
    q = pd.to_numeric(p["QUOTED_AMT"], errors="coerce")
    out["LOG_QUOTED_AMT"] = np.log(q.clip(lower=1))
    d = drv[drv.POLICY_ID.isin(p.index)]
    v = veh[veh.POLICY_ID.isin(p.index)]
    gd, gv = d.groupby("POLICY_ID"), v.groupby("POLICY_ID")
    nveh_rows = gv.size().reindex(p.index)
    out["PRICE_PER_VEHICLE"] = q / nveh_rows.clip(lower=1)
    out["VEH_ROWS"] = nveh_rows
    dg = pd.cut(p["NUM_DRIVERS"], [0, 2, 3, np.inf], labels=["1-2", "3", "4+"]).astype(str)
    vg = pd.cut(nveh_rows, [0, 2, 4, np.inf], labels=["1-2", "3-4", "5+"]).astype(str)
    out["DRIVER_X_VEH_ROWS_GROUP"] = dg + " drivers x " + vg + " cars"
    for c in ["CREDIT_SCORE", "PRIOR_CLAIMS_CNT", "NUM_DRIVERS", "TOTAL_NUM_VEH", "CAT_ZONE",
              "MULTI_QUOTE_IND", "DAYS_TO_FOLLOWUP"]:
        out[c] = pd.to_numeric(p[c], errors="coerce")
    for c in ["PRIOR_CARRIER_GRP", "DISCOUNT_IND", "HOME_POLICY_IND", "COV_PKG_TYPE", "STATE_CD",
              "PRIMARY_PARKING", "QUOTE_CHANNEL"]:
        out[c] = p[c].astype(object).where(p[c].notna(), "MISSING").astype(str)
    z = pd.to_numeric(p["ZIP_CD"], errors="coerce")
    out["ZIP3"] = (z // 100).astype("Int64").astype(str).replace("<NA>", "MISSING")
    out["AGE_MEAN"] = gd.DRIVER_AGE.mean()
    out["AGE_MIN"] = gd.DRIVER_AGE.min()
    out["AGE_MAX"] = gd.DRIVER_AGE.max()
    out["EDU_SHARE"] = gd.HIGH_EDU_IND.mean()
    out["MARRIED_SHARE"] = gd.MARITAL_STATUS.apply(lambda s: (s == "married").mean())
    out["MALE_SHARE"] = gd.GENDER.apply(lambda s: (s == "M").mean())
    out["OWNER_SHARE"] = gd.LIVING_STATUS.apply(lambda s: (s == "own").mean())
    out["DEPENDENT_CNT"] = gd.LIVING_STATUS.apply(lambda s: (s == "dependent").sum())
    out["SAFETY_RATING_MEAN"] = gd.SAFETY_RATING.mean()
    out["ACCIDENT_FREE_MIN"] = gd.ACCIDENT_FREE_YRS.min()
    out["COMMUTE_MEAN"] = gd.COMMUTE_MILES_DAILY.mean()
    out["TELEMATICS_SHARE"] = gd.TELEMATICS_OPT_IN.mean()
    out["VEH_PER_DRIVER"] = out["TOTAL_NUM_VEH"] / out["NUM_DRIVERS"].clip(lower=1)
    out["VEH_AGE_MEAN"] = gv.VEHICLE_AGE.mean()
    out["VEH_AGE_MAX"] = gv.VEHICLE_AGE.max()
    out["MILEAGE_MEAN"] = gv.ANNUAL_MILEAGE.mean()
    out["VEH_SAFETY_MEAN"] = gv.SAFETY_FEATURE_SCORE.mean()
    out["ANTI_THEFT_SHARE"] = gv.ANTI_THEFT_IND.mean()
    out["GARAGE_SHARE"] = gv.GARAGE_IND.mean()
    out["FINANCED_SHARE"] = gv.OWNERSHIP_TYPE.apply(lambda s: s.isin(["leased", "loaned"]).mean())
    prim = v[v.CAR_NO == 1].set_index("POLICY_ID")["MAKE_MODEL"].str.split(":").str[0].str.strip()
    out["PRIMARY_MAKE"] = prim.reindex(p.index).fillna("MISSING").astype(str)
    dt = pd.to_datetime(p["QUOTE_DT"])
    out["QUOTE_YEAR"] = dt.dt.year.values
    out["ERA_2017"] = (dt.dt.year >= 2017).astype(int).values
    out["QUOTE_MONTH"] = dt.dt.month.values
    for c in CAT_FEATURES:  # CatBoost needs text, not blanks, for missing categories
        out[c] = out[c].fillna("MISSING").astype(str)
    return out.reset_index(drop=True)


def load_features():
    lab, hp, drv, veh = load_raw()
    X = build_features(lab, drv, veh)
    H = build_features(hp, drv, veh)
    y = lab["CONVERT_IND"].astype(int).to_numpy()
    return X, y, H, lab, hp


def folds(y):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    return [(k // 5, k % 5, tr, va) for k, (tr, va) in enumerate(rskf.split(np.zeros(len(y)), y))]


def group_of(feature):
    return {f: g for f, g, *_ in CANDIDATES}[feature]


def group_map(features):
    out = {}
    for f in features:
        out.setdefault(group_of(f), []).append(f)
    return out


def is_cat(series):
    return not pd.api.types.is_numeric_dtype(series)


def cats_in(features):
    return [c for c in features if c in CAT_FEATURES]
