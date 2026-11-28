"""Deck figure: error analysis - failure-mode profiles, segment ranking, calibration by era."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TAB, FIG = ROOT / "deck/tables", ROOT / "deck/figures"
BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"
GREY, GREEN = "#8f8d87", "#0e7c5a"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 110,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.facecolor": "white", "figure.facecolor": "white"})
PCT = mpl.ticker.PercentFormatter(1, decimals=0)

prof = pd.read_csv(TAB / "error_profiles.csv", index_col=0)
segs = pd.read_csv(TAB / "error_segments.csv")
cal = pd.read_csv(TAB / "error_calibration_era.csv")

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12.8, 3.65),
                                 gridspec_kw=dict(width_ratios=[1.22, 1.0, 0.92], wspace=0.44))

# ---- panel 1: who the model gets wrong, indexed to the whole book ----
attrs = [("premium_med", "Premium\n(median)"), ("edu_mean", "Educated\ndriver share"),
         ("credit_mean", "Credit\nscore"), ("age_mean", "Driver age\n(mean)")]
groups = [("top-decile buyers", "Top 10%: bought", BLUE),
          ("top-decile false positives", "Top 10%: did not buy", ORANGE),
          ("missed buyers (dec 6-10)", "Buyers we ranked in the bottom half", GREY)]
base = prof.loc["all quotes"]
xs = np.arange(len(attrs))
wd = 0.26
vals = {row: [prof.loc[row, k] / base[k] for k, _ in attrs] for row, _, _ in groups}
for j, (row, lab, col) in enumerate(groups):
    a1.bar(xs + (j - 1) * wd, vals[row], wd, color=col, label=lab, zorder=3)
tp, fp, ms = [vals[g[0]] for g in groups]
for x, v1, v2, v3 in zip(xs, tp, fp, ms):
    a1.text(x - wd / 2, max(v1, v2) + 0.03, f"{v1:.2f} / {v2:.2f}", ha="center", va="bottom",
            fontsize=7.4, color=INK, fontweight="bold")
    a1.text(x + wd, v3 + 0.03, f"{v3:.2f}", ha="center", va="bottom", fontsize=7.4,
            color=GREY, fontweight="bold")
a1.axhline(1.0, color=INK, lw=1.0, zorder=4,
           label="the average of all 29,496 quotes")
a1.set_xticks(xs); a1.set_xticklabels([l for _, l in attrs])
a1.set_ylabel("ratio to the average quote")
a1.set_ylim(0, 2.26)
a1.set_title("Top 10% buyers and non-buyers look the same", fontsize=9.5)
a1.set_xlabel("median premium \\$2,589 bought vs \\$2,596 not bought;  credit score 677 for both",
              fontsize=7.4, color=GREY, labelpad=6)
a1.legend(loc="upper left", fontsize=7.4, handlelength=1.4, labelspacing=0.34)

# ---- panel 2: where the ranking is weaker ----
pick = pd.concat([segs[segs.cut == "era"], segs[segs.cut == "premium quartile"]])
lbl = {"2015-16": "2015-16  (price period)", "2017-18": "2017-18  (education period)",
       "Q1 cheapest": "Premium Q1  cheapest", "Q2": "Premium Q2", "Q3": "Premium Q3",
       "Q4 dearest": "Premium Q4  dearest"}
names = [lbl[v] for v in pick.level]
yy = np.arange(len(pick))[::-1]
cols = [ORANGE if v in ("2015-16", "Q1 cheapest") else BLUE for v in pick.level]
a2.barh(yy, pick.auc, 0.62, color=cols, zorder=3)
for y, v, n in zip(yy, pick.auc, pick.n):
    a2.text(v - 0.004, y, f"{v:.3f}", ha="right", va="center", fontsize=7.6,
            color="white", fontweight="bold")
    a2.text(0.606, y, f"n={n:,}", ha="left", va="center", fontsize=7.0, color=INK2)
a2.axvline(0.7055, color=INK, lw=1.1, ls="--", zorder=4)
a2.text(0.7075, len(pick) - 0.72, "all quotes, scores\npooled  0.7055", fontsize=7.4, color=INK,
        va="top")
a2.set_yticks(yy); a2.set_yticklabels(names, fontsize=7.8)
a2.set_xlim(0.60, 0.745); a2.set_xlabel("out-of-fold AUC inside the segment")
a2.set_title("The 2015-16 market is harder to rank", fontsize=9.5)
a2.grid(axis="y", visible=False)

# ---- panel 3: calibration holds in both regimes ----
for e, col, mk in [("2015-16", ORANGE, "o"), ("2017-18", BLUE, "s")]:
    g = cal[cal.era == e]
    a3.plot(g.pred, g.obs, mk + "-", color=col, ms=5, lw=1.5, label=e, zorder=3)
lim = [0.02, 0.27]
a3.plot(lim, lim, ls=":", color=INK2, lw=1.0, zorder=2)
a3.text(0.235, 0.218, "perfect", fontsize=7.4, color=INK2, rotation=38)
a3.set_xlim(*lim); a3.set_ylim(*lim)
a3.xaxis.set_major_formatter(PCT); a3.yaxis.set_major_formatter(PCT)
a3.set_xlabel("predicted conversion"); a3.set_ylabel("observed conversion")
a3.set_title("Calibration holds in both periods", fontsize=9.5)
a3.legend(loc="upper left", fontsize=7.8)

fig.savefig(FIG / "fig_x1_error.png")
fig.savefig(FIG / "fig_x1_error.pdf")
plt.close(fig)
im = plt.imread(FIG / "fig_x1_error.png")
print("saved fig_x1_error", im.shape[1], "x", im.shape[0])
