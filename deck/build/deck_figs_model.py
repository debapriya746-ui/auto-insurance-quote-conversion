"""Deck figures: model performance, calibration, variable selection, era regime."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TAB, FIG = ROOT / "deck/tables", ROOT / "deck/figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"
GREY = "#b8b6b0"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 110, "savefig.dpi": 300,
    "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.facecolor": "white",
    "figure.facecolor": "white"})
PCT = mpl.ticker.PercentFormatter(1, decimals=0)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("saved", name, flush=True)


summ = pd.read_csv(TAB / "model_summary.csv", index_col=0)
dec = pd.read_csv(TAB / "decile_table.csv")
cal = pd.read_csv(TAB / "calibration_table.csv")
roc = pd.read_csv(TAB / "roc_curve.csv")
sets = pd.read_csv(ROOT / "variable_selection/outputs/step6_sets.csv")
grp = pd.read_csv(ROOT / "variable_selection/outputs/step4_group_importance.csv")
BASE = 0.111744

# ---------- M1: method ladder, two honest panels ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.5), gridspec_kw=dict(width_ratios=[1, 1.25]))
early = pd.DataFrame({"m": ["Logistic\nregression", "LightGBM", "XGBoost"],
                      "auc": [0.6132, 0.6689, 0.6741], "sd": [0.0142, 0.0126, 0.0102]})
a1.bar(early.m, early.auc, yerr=early.sd, capsize=3, color=[GREY, GREY, BLUE], width=0.6,
       error_kw=dict(ecolor=INK2, lw=1))
for i, r in early.iterrows():
    a1.text(i, r.auc + r.sd + 0.004, f"{r.auc:.4f}", ha="center", fontsize=8, fontweight="bold")
a1.set_ylim(0.55, 0.73)
a1.set_ylabel("Cross-validated AUC-ROC")
a1.set_title("Stage 1   screening\n5-fold CV, raw columns", loc="left")

fin = summ.loc[["ebm", "xgb", "cb_era", "cb", "blend_rank"]].copy()
fin["label"] = ["EBM\n(glassbox)", "XGBoost", "CatBoost\nera-split", "CatBoost", "Blend of 4\n(FINAL)"]
cols = [GREY, GREY, GREY, GREY, ORANGE]
a2.bar(fin.label, fin.auc_mean, yerr=fin.auc_sd, capsize=3, color=cols, width=0.62,
       error_kw=dict(ecolor=INK2, lw=1))
for i, r in enumerate(fin.itertuples()):
    a2.text(i, r.auc_mean + r.auc_sd + 0.0012, f"{r.auc_mean:.4f}", ha="center", fontsize=8, fontweight="bold")
a2.set_ylim(0.680, 0.722)
a2.set_ylabel("AUC-ROC")
a2.set_title("Stage 2   final architecture\n5x3 repeated CV (15 folds), 16 selected variables + era splits",
             loc="left")
a2.text(0.02, 0.97, "Blend beats the best single model\nin 14 of 15 folds  (+0.0029)",
        transform=a2.transAxes, ha="left", va="top", fontsize=8, color=ORANGE, fontweight="bold")
fig.text(0.005, -0.06, "Error bars = 1 SD across folds. Stage 1 and Stage 2 use different folds and variable sets, "
                       "so compare within a panel only.", fontsize=7.5, color=INK2)
save(fig, "fig_m1_method_ladder")

# ---------- M2: decile lift + cumulative capture ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
c = [ORANGE if d <= 2 else GREY for d in dec.decile]
a1.bar(dec.decile, dec.observed, color=c, width=0.72)
a1.axhline(BASE, color=INK, lw=1.2, ls="--")
a1.text(10.4, BASE + 0.005, f"overall {BASE:.1%}", ha="right", fontsize=8, fontweight="bold")
for r in dec.itertuples():
    a1.text(r.decile, r.observed + 0.006, f"{r.lift:.2f}x", ha="center", fontsize=7.2,
            fontweight="bold" if r.decile <= 2 else "normal",
            color=ORANGE if r.decile <= 2 else INK2)
a1.set_xticks(range(1, 11))
a1.set_xlabel("Score group, 10% of quotes each   (1 = highest predicted)")
a1.set_ylabel("Observed conversion rate")
a1.yaxis.set_major_formatter(PCT)
a1.set_ylim(0, 0.335)
a1.set_title("Observed conversion by score group", loc="left")

a2.plot(np.r_[0, dec.cum_quotes_pct], np.r_[0, dec.cum_capture], "-o", color=ORANGE, lw=2, ms=4.5,
        label="Model-ranked follow-up")
a2.plot([0, 1], [0, 1], ls="--", color=INK2, lw=1.1, label="Random follow-up")
a2.fill_between(np.r_[0, dec.cum_quotes_pct], np.r_[0, dec.cum_quotes_pct], np.r_[0, dec.cum_capture],
                color=ORANGE, alpha=0.10)
for q, cc in [(0.1, dec.cum_capture[0]), (0.2, dec.cum_capture[1]), (0.3, dec.cum_capture[2])]:
    a2.annotate(f"{cc:.0%}", (q, cc), textcoords="offset points", xytext=(6, -11),
                fontsize=8.5, fontweight="bold", color=ORANGE)
a2.set_xlabel("Share of quotes worked   (highest-scoring first)")
a2.set_ylabel("Share of all buyers found")
a2.xaxis.set_major_formatter(PCT)
a2.yaxis.set_major_formatter(PCT)
a2.set_xlim(0, 1)
a2.set_ylim(0, 1)
a2.legend(loc="lower right")
a2.set_title("Buyers found for each share of quotes worked", loc="left")
fig.suptitle("Business value: the top 20% of quotes holds 42% of all buyers", x=0.005, ha="left",
             fontsize=11, fontweight="bold")
fig.text(0.005, -0.055, "Out-of-fold predictions on 29,496 labeled quotes (3,296 buyers). "
                        "Groups of 2,949-2,950 quotes each.", fontsize=7.5, color=INK2)
save(fig, "fig_m2_decile_lift")

# ---------- M3: calibration + ROC ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
a1.plot([0, 0.31], [0, 0.31], ls="--", color=INK2, lw=1.1, label="Perfect calibration")
a1.errorbar(cal.pred, cal.obs, yerr=[cal.obs - cal.lo, cal.hi - cal.obs], fmt="o", color=ORANGE,
            ms=6, lw=1.2, capsize=3, ecolor=INK2, label="Observed (95% Wilson CI)")
a1.set_xlabel("Mean predicted conversion probability")
a1.set_ylabel("Observed conversion rate")
a1.xaxis.set_major_formatter(PCT)
a1.yaxis.set_major_formatter(PCT)
a1.set_xlim(0, 0.32)
a1.set_ylim(0, 0.32)
a1.legend(loc="upper left")
a1.set_title("Calibration   10 equal-count bins", loc="left")
a1.text(0.97, 0.06, "Brier score 0.0930\nLargest gap 1.7pp (top bin)", transform=a1.transAxes,
        ha="right", fontsize=8, color=INK2)

a2.plot(roc.fpr, roc.tpr, color=ORANGE, lw=2, label="Final blend   AUC 0.7055")
a2.plot([0, 1], [0, 1], ls="--", color=INK2, lw=1.1, label="No skill   AUC 0.500")
a2.fill_between(roc.fpr, roc.fpr, roc.tpr, color=ORANGE, alpha=0.10)
a2.set_xlabel("False positive rate")
a2.set_ylabel("True positive rate")
a2.set_xlim(0, 1)
a2.set_ylim(0, 1)
a2.legend(loc="lower right")
a2.set_title("ROC curve   pooled out-of-fold predictions", loc="left")
fig.text(0.005, -0.055, "Probabilities come from the equal-weight average of the four members; the ranking uses the "
                        "rank average. The two differ by 0.0003 AUC.", fontsize=7.5, color=INK2)
save(fig, "fig_m3_calibration_roc")

# ---------- V1: parsimony curve ----------
fig, ax = plt.subplots(figsize=(7.2, 3.8))
s = sets[sets.set.str.startswith("top_")].copy()
s["k"] = s.set.str.replace("top_", "").astype(int)
s = s.sort_values("k")
best = s.mean_auc.max()
lim = best - s.loc[s.mean_auc.idxmax(), "se"]
ax.errorbar(s.k, s.mean_auc, yerr=s.sd, fmt="-o", color=BLUE, ms=5, lw=1.8, capsize=3, ecolor=GREY,
            label="Nested-CV AUC by number of variable groups")
ax.axhline(best, color=INK2, lw=0.9, ls=":")
ax.axhline(lim, color=ORANGE, lw=1.4, ls="--", label=f"One-standard-error limit   {lim:.4f}")
ax.scatter([12], [s.set_index("k").loc[12, "mean_auc"]], s=170, facecolor="none", edgecolor=ORANGE, lw=2.2,
           zorder=5)
ax.annotate("CHOSEN\n11 groups / 16 variables\nAUC 0.7031", (12, 0.7031), textcoords="offset points",
            xytext=(14, -34), fontsize=8.5, fontweight="bold", color=ORANGE)
ax.scatter([31], [sets.set_index("set").loc["all", "mean_auc"]], s=55, color=GREY, zorder=5)
ax.annotate("all 31 groups / 43 variables\nAUC 0.7016", (31, 0.7016), textcoords="offset points",
            xytext=(-104, 10), fontsize=8, color=INK2)
ax.plot([12, 31], [0.7031, 0.7016], color=GREY, lw=0.9, ls=":")
ax.set_xlabel("Number of variable groups kept (ranked by grouped permutation importance)")
ax.set_ylabel("AUC-ROC   (nested CV)")
ax.set_xticks([3, 5, 7, 9, 12, 15, 20, 31])
ax.set_ylim(0.615, 0.715)
ax.legend(loc="lower right")
fig.text(0.0, -0.075, "Groups are ranked inside each fold, so the ranking never sees the fold it is scored on. "
                      "Dropping the six regulated groups\n(gender, marital status, education, credit, ZIP, age) "
                      "costs 0.0204 AUC - reported, not hidden.", fontsize=8.5, color=INK2)
save(fig, "fig_v1_parsimony")

# ---------- V2: grouped permutation importance ----------
fig, ax = plt.subplots(figsize=(7.4, 5.0))
g = grp.sort_values("mean_drop", ascending=True).tail(20)
kept_groups = set(pd.read_csv(ROOT / "variable_selection/outputs/step6_chosen_features.csv").group)
cols = [ORANGE if n in kept_groups else GREY for n in g.group]
PLAIN = {"cat_zone": "catastrophe zone", "zip": "ZIP region", "time": "quote year",
         "listed_vehicles": "cars listed", "household_age": "household age",
         "prior_carrier": "prior carrier", "household_size": "drivers on policy",
         "vehicle_make": "car make", "living_status": "owns or rents",
         "driving_record": "driving record", "vehicle_safety": "car safety",
         "home_bundle": "home policy", "usage": "miles driven"}
ax.barh(g.group.map(lambda n: PLAIN.get(n, n.replace("_", " "))), g.mean_drop, xerr=g.sd_drop,
        color=cols, height=0.72, error_kw=dict(ecolor=INK2, lw=0.9))
ax.axvline(0, color=INK, lw=0.9)
for i, r in enumerate(g.itertuples()):
    ax.text(r.mean_drop + r.sd_drop + 0.0007, i, f"{r.mean_drop:.4f}", va="center", fontsize=7.4,
            color=ORANGE if r.group in kept_groups else INK2,
            fontweight="bold" if r.group in kept_groups else "normal")
ax.set_xlabel("AUC lost when the whole group is shuffled   (mean over 15 fits)")
ax.set_xlim(-0.002, 0.042)
ax.text(0.98, 0.06, "orange = kept in the final 16\ngrey = dropped", transform=ax.transAxes, ha="right",
        fontsize=8, color=INK2)
fig.text(0.0, -0.055, "The 20 strongest of 31 groups are shown. Columns are shuffled in business groups, not one at "
                      "a time, so duplicated columns cannot hide\neach other's importance. Channel, multi-quote "
                      "shopping and follow-up speed score at or below zero: they carry no signal in this data.",
         fontsize=8, color=INK2)
save(fig, "fig_v2_group_importance")

# ---------- V3: the 2017 regime break ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
sel = grp[grp.group.isin(["price", "education", "household_age", "cat_zone", "zip", "time"])].copy()
sel["label"] = sel.group.map({"price": "Price", "education": "Driver education", "household_age": "Household age",
                              "cat_zone": "Catastrophe zone", "zip": "ZIP region", "time": "Time"})
sel = sel.sort_values("mean_drop", ascending=True)
yy = np.arange(len(sel))
h = 0.36
a1.barh(yy + h / 2, sel.drop_2015_16, height=h, color=BLUE, label="2015-16")
a1.barh(yy - h / 2, sel.drop_2017_18, height=h, color=ORANGE, label="2017-18")
a1.set_yticks(yy)
a1.set_yticklabels(sel.label)
for i, r in enumerate(sel.itertuples()):
    a1.text(r.drop_2015_16 + 0.0012, i + h / 2, f"{r.drop_2015_16:.4f}", va="center", fontsize=7.2, color=BLUE)
    a1.text(r.drop_2017_18 + 0.0012, i - h / 2, f"{r.drop_2017_18:.4f}", va="center", fontsize=7.2, color=ORANGE)
a1.axvline(0, color=INK, lw=0.9)
a1.set_xlim(-0.002, 0.075)
a1.set_xlabel("AUC lost when the group is permuted")
a1.legend(loc="lower right")
a1.set_title("Same variables, two different markets", loc="left")

rows = [("Price", 0.024970687586391743, 0.001595533422670307),
        ("Driver\neducation", 0.0010598040858267618, 0.06034853147263773)]
x = np.arange(2)
w = 0.34
a2.bar(x - w / 2, [r[1] for r in rows], w, color=BLUE, label="2015-16")
a2.bar(x + w / 2, [r[2] for r in rows], w, color=ORANGE, label="2017-18")
for i, r in enumerate(rows):
    a2.text(i - w / 2, r[1] + 0.0018, f"{r[1]:.4f}", ha="center", fontsize=8.5, fontweight="bold", color=BLUE)
    a2.text(i + w / 2, r[2] + 0.0018, f"{r[2]:.4f}", ha="center", fontsize=8.5, fontweight="bold", color=ORANGE)
a2.set_xticks(x)
a2.set_xticklabels([r[0] for r in rows])
a2.set_ylim(0, 0.078)
a2.set_ylabel("AUC lost when permuted")
a2.legend(loc="upper left")
a2.annotate("price stops\nmattering", (0.17, 0.0016), textcoords="offset points", xytext=(6, 30),
            fontsize=8, fontweight="bold", color=ORANGE,
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))
a2.annotate("education becomes\nthe top driver", xy=(0.82, 0.056), xycoords="data",
            xytext=(0.42, 0.78), textcoords="axes fraction", ha="center",
            fontsize=8, fontweight="bold", color=ORANGE,
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))
a2.set_title("The reversal, in two numbers", loc="left")
fig.text(0.005, -0.055, "Grouped permutation importance computed separately within each era, inside the same 15 "
                        "cross-validation fits. Price loses 94% of its\nexplanatory power after 2017; driver "
                        "education gains 57x.", fontsize=7.5, color=INK2)
save(fig, "fig_v3_era_regime")
print("done")
