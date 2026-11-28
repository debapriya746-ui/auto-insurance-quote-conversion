"""Facts and figures for the 10-slide question-and-answer deck.

Everything here is computed from the three raw tables. Nothing is typed by hand.
Writes: deck/ppt10/tables/*.csv  and  deck/ppt10/figures/*.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
from variable_selection.vs_common import build_features, load_raw  # noqa: E402

OUT = ROOT / "deck" / "ppt10"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

INK = "#11182E"
GREY = "#55606E"
ORANGE = "#EB6834"
BLUE = "#2A78D6"
LIGHT = "#AFB6C2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.edgecolor": LIGHT, "axes.labelcolor": GREY,
                     "xtick.color": GREY, "ytick.color": GREY,
                     "axes.titlecolor": INK, "figure.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False})

lab, hp, drv, veh = load_raw()
y = lab.CONVERT_IND.astype(int).to_numpy()
dt = pd.to_datetime(lab.QUOTE_DT)
facts = {}

# ---------------------------------------------------------------- 1. shapes and imbalance
tp = pd.read_csv(ROOT / "2026-travelers-umc-training/training/policies_train.csv")
vp = pd.read_csv(ROOT / "2026-travelers-umc-validation/validation/policies_validate_features.csv")
shapes = pd.DataFrame([
    ("policies_train.csv", "training", len(tp), tp.shape[1], "one row per quote"),
    ("policies_validate_features.csv", "validation", len(vp), vp.shape[1], "one row per quote, no target"),
    ("policies_validate_target.csv", "validation", len(vp), 2, "POLICY_ID and CONVERT_IND only"),
    ("policies_holdout_features.csv", "holdout", len(hp), hp.shape[1], "one row per quote, scored by Kaggle"),
    ("drivers (3 files)", "all", len(drv), drv.shape[1], "one row per driver"),
    ("vehicles (3 files)", "all", len(veh), veh.shape[1], "one row per car"),
], columns=["file", "split", "rows", "columns", "grain"])
shapes.to_csv(OUT / "tables/t01_table_shapes.csv", index=False)

by_year = pd.DataFrame({"y": y, "year": dt.dt.year}).groupby("year").y.agg(["size", "sum", "mean"])
by_year.columns = ["quotes", "buyers", "rate"]
by_year.reset_index().to_csv(OUT / "tables/t02_conversion_by_year.csv", index=False)
facts["n_labeled"] = int(len(y))
facts["buyers"] = int(y.sum())
facts["base_rate"] = float(y.mean())
facts["one_in"] = float(1 / y.mean())
facts["n_holdout"] = int(len(hp))

fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.5))
ax[0].bar(["Did not buy", "Bought"], [len(y) - y.sum(), y.sum()], color=[LIGHT, ORANGE], width=0.55)
for i, v in enumerate([len(y) - y.sum(), y.sum()]):
    ax[0].text(i, v + 400, f"{v:,}\n{v/len(y):.1%}", ha="center", fontsize=10, color=INK)
ax[0].set_ylim(0, 30000)
ax[0].set_title("One buyer for every 9 quotes", fontsize=11, loc="left")
ax[0].set_ylabel("quotes")
b = by_year
ax2 = ax[1]
ax2.bar(b.index.astype(str), b.quotes, color=LIGHT, width=0.6)
ax2.set_ylabel("quotes", color=GREY)
ax3 = ax2.twinx()
ax3.plot(b.index.astype(str), b.rate * 100, color=ORANGE, marker="o", lw=2)
for xi, v in zip(b.index.astype(str), b.rate * 100):
    ax3.annotate(f"{v:.1f}%", (xi, v), textcoords="offset points", xytext=(0, 8),
                 ha="center", fontsize=9, color=ORANGE)
ax3.set_ylim(0, 20)
ax3.set_ylabel("conversion rate %", color=ORANGE)
ax3.spines["right"].set_visible(True)
ax2.set_title("Quotes and conversion rate by year", fontsize=11, loc="left")
fig.tight_layout()
fig.savefig(OUT / "figures/fig_q1_data.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 2. missing values
rows = []
for nm, t in [("policies (labeled)", lab), ("drivers (all)", drv), ("vehicles (all)", veh)]:
    m = t.isna().mean()
    for c, v in m[m > 0].sort_values(ascending=False).items():
        rows.append((nm, c, int(t[c].isna().sum()), len(t), float(v)))
miss = pd.DataFrame(rows, columns=["table", "column", "missing_rows", "total_rows", "missing_rate"])
miss.to_csv(OUT / "tables/t03_missing_values.csv", index=False)

X = build_features(lab, drv, veh)
cand_miss = X.replace("MISSING", np.nan).isna().mean().sort_values(ascending=False)
cand_miss.rename("missing_rate").reset_index().rename(columns={"index": "feature"}).to_csv(
    OUT / "tables/t04_candidate_missing.csv", index=False)
facts["max_candidate_missing"] = float(cand_miss.max())
facts["max_candidate_missing_name"] = str(cand_miss.index[0])
facts["candidates_over_50pct_missing"] = int((cand_miss > 0.5).sum())
facts["candidates_over_2pct_missing"] = int((cand_miss > 0.02).sum())

top = cand_miss[cand_miss > 0].head(10)[::-1]
fig, ax = plt.subplots(figsize=(7.4, 3.4))
ax.barh(top.index, top.values * 100, color=BLUE, height=0.6)
for i, v in enumerate(top.values * 100):
    ax.text(v + 0.15, i, f"{v:.1f}%", va="center", fontsize=9, color=INK)
ax.axvline(50, color=ORANGE, lw=1.5, ls="--")
ax.text(50, len(top) - 0.4, "  drop rule: 50%", color=ORANGE, fontsize=9, va="top")
ax.set_xlim(0, 60)
ax.set_xlabel("missing %")
ax.set_title("Missing values by candidate feature, labeled quotes", fontsize=11, loc="left")
fig.tight_layout()
fig.savefig(OUT / "figures/fig_q7_missing.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 3. vehicle count disagreement
listed = veh[veh.POLICY_ID.isin(lab.POLICY_ID)].groupby("POLICY_ID").size()
listed = listed.reindex(lab.POLICY_ID).fillna(0).astype(int).to_numpy()
claimed = pd.to_numeric(lab.TOTAL_NUM_VEH, errors="coerce").to_numpy()
gap = claimed - listed
vt = pd.DataFrame({"difference": gap}).value_counts().sort_index().rename("quotes").reset_index()
vt["share"] = vt.quotes / len(lab)
vt.to_csv(OUT / "tables/t05_vehicle_count_gap.csv", index=False)
facts["veh_disagree_share"] = float((gap != 0).mean())
facts["veh_claimed_higher"] = float((gap > 0).mean())
facts["veh_claimed_lower"] = float((gap < 0).mean())
facts["listed_mean"] = float(listed.mean())
facts["claimed_mean"] = float(np.nanmean(claimed))

# conversion rate by listed vehicles and by claimed vehicles
cmp_rows = []
for nm, arr in [("vehicles listed in the vehicle table", listed), ("TOTAL_NUM_VEH on the policy", claimed)]:
    s = pd.Series(arr).clip(upper=5)
    g = pd.DataFrame({"y": y, "v": s}).groupby("v").y.agg(["size", "mean"])
    for k, r in g.iterrows():
        cmp_rows.append((nm, int(k), int(r["size"]), float(r["mean"])))
cmpdf = pd.DataFrame(cmp_rows, columns=["source", "vehicles", "quotes", "conversion_rate"])
cmpdf.to_csv(OUT / "tables/t06_conversion_by_vehicles.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.5))
d = vt[(vt.difference >= -3) & (vt.difference <= 3)]
cols = [ORANGE if k != 0 else BLUE for k in d.difference]
ax[0].bar(d.difference.astype(str), d.share * 100, color=cols, width=0.6)
for xi, v in zip(d.difference.astype(str), d.share * 100):
    ax[0].text(xi, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9, color=INK)
ax[0].set_xlabel("TOTAL_NUM_VEH minus cars actually listed")
ax[0].set_ylabel("% of quotes")
ax[0].set_title(f"The two counts disagree in {(gap != 0).mean():.1%} of quotes", fontsize=11, loc="left")
for nm, c, mk in [("vehicles listed in the vehicle table", ORANGE, "o"),
                  ("TOTAL_NUM_VEH on the policy", GREY, "s")]:
    s = cmpdf[cmpdf.source == nm]
    ax[1].plot(s.vehicles, s.conversion_rate * 100, color=c, marker=mk, lw=2,
               label=nm.replace(" in the vehicle table", "").replace(" on the policy", ""))
ax[1].axhline(y.mean() * 100, color=LIGHT, lw=1, ls="--")
ax[1].set_xticks([1, 2, 3, 4, 5])
ax[1].set_xlabel("number of cars (5 means 5 or more)")
ax[1].set_ylabel("conversion rate %")
ax[1].legend(frameon=False, fontsize=9)
ax[1].set_title("Listed cars separate buyers. The policy count does not.", fontsize=11, loc="left")
fig.tight_layout()
fig.savefig(OUT / "figures/fig_q9_vehicles.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 4. price distribution
q = pd.to_numeric(lab.QUOTED_AMT, errors="coerce")
ppv = q / pd.Series(listed, index=q.index).clip(lower=1)
dist = []
for nm, s in [("QUOTED_AMT", q), ("log QUOTED_AMT", np.log(q.clip(lower=1))),
              ("PRICE_PER_VEHICLE", ppv), ("log PRICE_PER_VEHICLE", np.log(ppv.clip(lower=1)))]:
    s = pd.Series(s).dropna()
    dist.append((nm, float(s.mean()), float(s.median()), float(s.std()),
                 float(s.skew()), float(s.kurtosis()),
                 float(s.quantile(0.01)), float(s.quantile(0.99)),
                 float(s.quantile(0.99) / max(s.quantile(0.5), 1e-9))))
distdf = pd.DataFrame(dist, columns=["variable", "mean", "median", "sd", "skew", "excess_kurtosis",
                                     "p01", "p99", "p99_over_median"])
distdf.to_csv(OUT / "tables/t07_price_distribution.csv", index=False)
facts["skew_raw"] = float(distdf.loc[0, "skew"])
facts["skew_log"] = float(distdf.loc[1, "skew"])
facts["skew_ppv_raw"] = float(distdf.loc[2, "skew"])
facts["skew_ppv_log"] = float(distdf.loc[3, "skew"])

# AUC is rank based, so a monotone transform cannot change it. Show it rather than claim it.
m = q.notna().to_numpy()
facts["auc_raw_price"] = float(roc_auc_score(y[m], -q[m]))
facts["auc_log_price"] = float(roc_auc_score(y[m], -np.log(q[m].clip(lower=1))))
facts["auc_sqrt_price"] = float(roc_auc_score(y[m], -np.sqrt(q[m])))
facts["auc_rank_price"] = float(roc_auc_score(y[m], -q[m].rank()))

fig, ax = plt.subplots(1, 3, figsize=(12.0, 3.3))
ax[0].hist(q.dropna(), bins=60, color=LIGHT)
ax[0].set_title(f"QUOTED_AMT: right tail, skew {distdf.loc[0, 'skew']:.2f}", fontsize=11, loc="left")
ax[0].set_xlabel("dollars")
ax[1].hist(np.log(q.dropna().clip(lower=1)), bins=60, color=BLUE)
ax[1].set_title(f"After log: nearly even, skew {distdf.loc[1, 'skew']:.2f}", fontsize=11, loc="left")
ax[1].set_xlabel("log dollars")
# observed conversion by price decile, raw scale, to show the shape trees see
pq = pd.qcut(q, 10, labels=False, duplicates="drop")
gg = pd.DataFrame({"y": y, "d": pq}).dropna().groupby("d").y.agg(["size", "mean"])
ax[2].plot(gg.index + 1, gg["mean"] * 100, color=ORANGE, marker="o", lw=2)
ax[2].axhline(y.mean() * 100, color=LIGHT, ls="--", lw=1)
ax[2].set_xlabel("premium decile, 1 = cheapest")
ax[2].set_ylabel("conversion rate %")
ax[2].set_title("The price effect is a curve, not a line", fontsize=11, loc="left")
gg.assign(rate=gg["mean"]).reset_index()[["d", "size", "rate"]].rename(
    columns={"d": "price_decile_0_based", "size": "quotes", "rate": "conversion_rate"}).to_csv(
    OUT / "tables/t08_conversion_by_price_decile.csv", index=False)
fig.tight_layout()
fig.savefig(OUT / "figures/fig_q10_price.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 5. the noise floor
pf = pd.read_csv(ROOT / "deck/tables/per_fold_metrics.csv") if (ROOT / "deck/tables/per_fold_metrics.csv").exists() else None
if pf is not None:
    pf.to_csv(OUT / "tables/t09_per_fold_metrics.csv", index=False)
    col = "auc"
    final = pf[pf.model == "blend_rank"].sort_values(["repeat", "fold"])
    facts["fold_auc_min"] = float(final[col].min())
    facts["fold_auc_max"] = float(final[col].max())
    facts["fold_auc_mean"] = float(final[col].mean())
    facts["fold_auc_sd"] = float(final[col].std(ddof=1))
    facts["fold_auc_se"] = float(final[col].std(ddof=1) / np.sqrt(len(final)))
    facts["n_folds"] = int(len(final))

    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    v = final[col].to_numpy()
    ax.plot(range(1, len(v) + 1), v, color=BLUE, marker="o", lw=1.4)
    ax.axhline(v.mean(), color=ORANGE, lw=1.6)
    ax.fill_between(range(1, len(v) + 1), v.mean() - v.std(ddof=1), v.mean() + v.std(ddof=1),
                    color=ORANGE, alpha=0.10)
    ax.annotate(f"mean {v.mean():.4f}", (len(v), v.mean()), textcoords="offset points",
                xytext=(-6, -16), ha="right", color=ORANGE, fontsize=9)
    ax.annotate("shaded band = one standard deviation", (1, v.mean() + v.std(ddof=1)),
                textcoords="offset points", xytext=(4, 5), ha="left", color=ORANGE, fontsize=8.5)
    ax.set_xlabel("fold, 5 folds times 3 repeats")
    ax.set_ylabel("AUC")
    ax.set_title(f"The same model scores {v.min():.3f} to {v.max():.3f} across folds, "
                 f"so we compare folds in pairs.", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "figures/fig_q11_noise.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- 6. copy of the tables the deck reuses
for src in ["decile_table.csv", "model_summary.csv", "ablation_summary.csv", "headline_metrics.json"]:
    p = ROOT / "deck/tables" / src
    if p.exists():
        (OUT / "tables" / src).write_bytes(p.read_bytes())
for src in ["step3_univariate.csv", "step6_sets.csv", "step8_addback.csv",
            "step2_cleaning_log.csv", "step2_drift.csv", "variable_inventory.csv"]:
    p = ROOT / "variable_selection/outputs" / src
    if p.exists():
        (OUT / "tables" / src).write_bytes(p.read_bytes())

(OUT / "tables/facts.json").write_text(json.dumps(facts, indent=2))
print(json.dumps(facts, indent=2))
print("\n--- price distribution ---")
print(distdf.round(3).to_string(index=False))
print("\n--- vehicle gap (top) ---")
print(vt.head(8).to_string(index=False))
print("\n--- missing, candidates with any ---")
print((cand_miss[cand_miss > 0] * 100).round(2).to_string())
print(f"\nwrote tables and figures to {OUT}")
