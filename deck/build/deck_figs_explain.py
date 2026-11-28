"""Deck figures: SHAP on the final model, raw-data regime evidence, era-split partial dependence."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TAB, FIG = ROOT / "deck/tables", ROOT / "deck/figures"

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
PCT1 = mpl.ticker.PercentFormatter(1, decimals=1)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("saved", name, flush=True)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


shap = pd.read_csv(TAB / "shap_importance_final.csv")
ebm = pd.read_csv(TAB / "ebm_term_importance.csv")
pdp = pd.read_csv(TAB / "pdp_era.csv")
op = pd.read_csv(TAB / "observed_price_by_era.csv")
oe = pd.read_csv(TAB / "observed_edu_by_era.csv")
BASE = 0.111744

NICE = {"AGE_MEAN": "Household mean driver age", "DRIVER_X_VEH_ROWS_GROUP": "Drivers x cars listed",
        "CAT_ZONE": "Catastrophe zone", "PRIOR_CARRIER_GRP": "Prior carrier",
        "EDU_POST2017": "Driver education  (2017-18 only)", "DISCOUNT_IND": "Discount offered",
        "STATE_CD": "State", "LOG_PRICE_PRE2017": "Premium  (2015-16 only)",
        "PRICE_PER_VEHICLE": "Premium per car", "ZIP3": "ZIP region (3-digit)",
        "EDU_SHARE": "Driver education  (both eras)", "QUOTE_YEAR": "Quote year",
        "LOG_QUOTED_AMT": "Premium  (both eras)", "COV_PKG_TYPE": "Coverage package",
        "LOG_PRICE_POST2017": "Premium  (2017-18 only)", "AGE_MIN": "Youngest driver age",
        "VEH_ROWS": "Cars listed on the quote", "AGE_MAX": "Oldest driver age",
        "EDU_PRE2017": "Driver education  (2015-16 only)", "ERA_2017": "Era flag (2017+)"}

# ---------- E1: SHAP + EBM importance, side by side ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.4, 4.8), gridspec_kw=dict(wspace=0.52))
s = shap.sort_values("mean_abs_shap").tail(14)
era_terms = {"EDU_POST2017", "LOG_PRICE_PRE2017", "LOG_PRICE_POST2017", "EDU_PRE2017"}
cols = [ORANGE if f in era_terms else BLUE for f in s.feature]
a1.barh([NICE.get(f, f) for f in s.feature], s.mean_abs_shap, color=cols, height=0.74)
for i, r in enumerate(s.itertuples()):
    a1.text(r.mean_abs_shap + 0.004, i, f"{r.mean_abs_shap:.3f}", va="center", fontsize=7.4, color=INK2)
a1.set_xlabel("Mean |SHAP| on the log-odds scale")
a1.set_xlim(0, 0.315)
a1.set_title("CatBoost   SHAP importance", loc="left")

e = ebm[~ebm.term.str.contains("&")].sort_values("importance").tail(14)
cols = [ORANGE if f in era_terms else BLUE for f in e.term]
a2.barh([NICE.get(f, f) for f in e.term], e.importance, color=cols, height=0.74)
for i, r in enumerate(e.itertuples()):
    a2.text(r.importance + 0.003, i, f"{r.importance:.3f}", va="center", fontsize=7.4, color=INK2)
a2.set_xlabel("Mean absolute score contribution")
a2.set_xlim(0, 0.315)
a2.set_title("EBM glassbox   term importance", loc="left")
fig.suptitle("Two independent model families agree on what matters", x=0.005, ha="left", fontsize=11,
             fontweight="bold")
fig.text(0.005, -0.045, "Orange = era-specific term. Both families put household age, the drivers-by-cars household "
                        "shape, geography and prior carrier on top, and both\nsplit price and education by era in the "
                        "same direction. SHAP computed on all 29,496 labeled quotes.", fontsize=7.5, color=INK2)
save(fig, "fig_e1_importance")

# ---------- E2: raw-data regime evidence ----------
def label_pts(ax, xs, rates, other, col, up_pad, dn_pad):
    """Label above when this series is the higher one at that x, below when it is the lower one."""
    for x, r, o in zip(xs, rates, other):
        hi_here = r >= o
        ax.text(x, r + (up_pad if hi_here else -dn_pad), f"{r:.1%}", ha="center",
                va="bottom" if hi_here else "top", fontsize=7.6, color=col, fontweight="bold")


fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.8, 3.7))
pr = {e: op[op.era == e].sort_values("pbin").rate.to_numpy() for e in ("2015-16", "2017-18")}
for era, col, mk, oth in [("2015-16", BLUE, "o", "2017-18"), ("2017-18", ORANGE, "s", "2015-16")]:
    d = op[op.era == era].sort_values("pbin")
    lo, hi = zip(*[wilson(r.rate * r.n, r.n) for r in d.itertuples()])
    a1.errorbar(d.pbin + 1, d.rate, yerr=[d.rate - np.array(lo), np.array(hi) - d.rate], fmt=f"-{mk}",
                color=col, lw=2, ms=6, capsize=3, ecolor=col, alpha=0.95, label=era)
    label_pts(a1, d.pbin + 1, pr[era], pr[oth], col, 0.013, 0.013)
a1.axhline(BASE, color=INK2, lw=1, ls=":")
a1.set_xticks([1, 2, 3, 4, 5])
a1.set_xticklabels(["$1.4k", "$2.5k", "$3.7k", "$5.7k", "$12k"])
a1.set_xlabel("Premium quintile   (median quoted premium)")
a1.set_ylabel("Observed conversion rate")
a1.yaxis.set_major_formatter(PCT)
a1.set_ylim(0.025, 0.205)
a1.legend(loc="upper right", title="Quote era", title_fontsize=8)
a1.set_title("Price drove buying before 2017", loc="left")
a1.text(0.03, 0.045, "2015-16: 16.0% -> 5.4%  (-10.6pp)\n2017-18: 12.0% -> 8.9%   (-3.1pp)",
        transform=a1.transAxes, fontsize=8, fontweight="bold", color=INK)

order = ["0", "<0.5", "0.5", ">0.5", "1"]
er = {e: oe[oe.era == e].set_index("ebin").loc[order].rate.to_numpy() for e in ("2015-16", "2017-18")}
for era, col, mk, oth in [("2015-16", BLUE, "o", "2017-18"), ("2017-18", ORANGE, "s", "2015-16")]:
    d = oe[oe.era == era].set_index("ebin").loc[order].reset_index()
    lo, hi = zip(*[wilson(r.rate * r.n, r.n) for r in d.itertuples()])
    a2.errorbar(np.arange(5), d.rate, yerr=[d.rate - np.array(lo), np.array(hi) - d.rate], fmt=f"-{mk}",
                color=col, lw=2, ms=6, capsize=3, ecolor=col, alpha=0.95, label=era)
    label_pts(a2, np.arange(5), er[era], er[oth], col, 0.028, 0.022)
a2.axhline(BASE, color=INK2, lw=1, ls=":")
a2.set_xticks(np.arange(5))
a2.set_xticklabels(["none", "under half", "half", "over half", "all"])
a2.set_xlabel("How many of the drivers went to college")
a2.set_ylabel("Observed conversion rate")
a2.yaxis.set_major_formatter(PCT)
a2.set_ylim(0.02, 0.37)
a2.legend(loc="upper left", title="Quote era", title_fontsize=8)
a2.set_title("Education drives buying after 2017", loc="left")
a2.text(0.31, 0.975, "2017-18 spread: 6.9% -> 26.0%  (3.8x)\n2015-16 spread: 7.5% -> 13.3%  (1.8x)",
        transform=a2.transAxes, va="top", fontsize=8, fontweight="bold", color=INK)
fig.text(0.005, -0.055, "Quintiles are cut within each era so the price comparison is like-for-like. "
                        "Bars = 95% Wilson intervals. Eras hold 18,471 and 11,025 quotes; the 64 quotes with no "
                        "premium and the 60\nwith no education value are left out of the panel that uses them.",
         fontsize=7.5, color=INK2)
save(fig, "fig_e2_regime_evidence")

# ---------- E3: era-split partial dependence ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.8, 3.7))
for era, col, mk in [("2015-16", BLUE, "o"), ("2017-18", ORANGE, "s")]:
    d = pdp[(pdp.kind == "price") & (pdp.era == era)]
    a1.plot(d.x, d.pred, f"-{mk}", color=col, lw=2, ms=5.5, label=era)
a1.set_xscale("log")
a1.xaxis.set_major_locator(mpl.ticker.FixedLocator([1500, 2000, 3000, 5000, 8000, 10000]))
a1.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"${v / 1000:g}k"))
a1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
a1.set_xlabel("Quoted annual premium   (log scale)")
a1.set_ylabel("Model-predicted conversion probability")
a1.yaxis.set_major_formatter(PCT)
a1.set_ylim(0.06, 0.155)
a1.legend(loc="upper right", title="Quote era", title_fontsize=8)
a1.set_title("Partial dependence   premium", loc="left")
a1.annotate("", xy=(10000, 0.0707), xytext=(10000, 0.1009),
            arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.1))
a1.text(9300, 0.085, "3.0pp\ngap", ha="right", fontsize=8, fontweight="bold", color=INK)
a1.text(0.03, 0.06, "2015-16 slope: -7.2pp\n2017-18 slope: -1.7pp", transform=a1.transAxes,
        fontsize=8, fontweight="bold", color=INK)

for era, col, mk in [("2015-16", BLUE, "o"), ("2017-18", ORANGE, "s")]:
    d = pdp[(pdp.kind == "education") & (pdp.era == era)]
    a2.plot(d.x, d.pred, f"-{mk}", color=col, lw=2, ms=5.5, label=era)
a2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
a2.set_xlabel("Share of drivers with higher education")
a2.set_ylabel("Model-predicted conversion probability")
a2.yaxis.set_major_formatter(PCT)
a2.set_ylim(0.06, 0.20)
a2.legend(loc="upper left", title="Quote era", title_fontsize=8)
a2.set_title("Partial dependence   driver education", loc="left")
a2.annotate("step change between\n0.5 and 0.75", (0.75, 0.1784), textcoords="offset points", xytext=(-96, -30),
            fontsize=8, fontweight="bold", color=ORANGE,
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2))
a2.text(0.97, 0.06, "2015-16 range: +1.0pp\n2017-18 range: +10.4pp", transform=a2.transAxes, ha="right",
        fontsize=8, fontweight="bold", color=INK)
fig.text(0.005, -0.055, "Partial dependence from the final CatBoost member, computed separately on the quotes of "
                        "each era so the curves are not extrapolated across the break.", fontsize=7.5, color=INK2)
save(fig, "fig_e3_pdp_era")
print("done")
