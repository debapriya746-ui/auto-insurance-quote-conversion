"""Deck figure: feature-engineering ablation ladder and the changes we rejected."""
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

ab = pd.read_csv(TAB / "ablation_summary.csv")
LBL = {"A0 policy table as given": "Policy table only, nothing joined",
       "A1 + driver-table rollups": "+ driver table summarised per quote",
       "A2 + listed-vehicle exposure": "+ vehicles listed, price per car",
       "A3 trim to chosen 16": "trim to the chosen 16 features",
       "A4 + era-masked price and education": "+ price and education split by period",
       "A5 4-model blend": "+ average of the 4 models"}
ab["lab"] = ab.rung.map(LBL)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.2, 3.5),
                             gridspec_kw=dict(width_ratios=[1.30, 1.0], wspace=0.56))

# ---------- left: the ladder ----------
yy = np.arange(len(ab))[::-1]
cols = [GREY] + [BLUE] * (len(ab) - 2) + [ORANGE]
a1.barh(yy, ab.auc, 0.60, color=cols, zorder=3)
for i, (y, r) in enumerate(zip(yy, ab.itertuples())):
    a1.text(r.auc - 0.0015, y, f"{r.auc:.4f}", ha="right", va="center", fontsize=8.4,
            color="white", fontweight="bold")
    if i:
        wins = "" if np.isnan(r.wins) else f"  ({int(r.wins)}/15 folds)"
        col = GREEN if r.passes is True or r.passes == "True" else INK2
        a1.text(r.auc + 0.0012, y, f"{r.gain:+.4f}{wins}", ha="left", va="center",
                fontsize=8.0, color=col, fontweight="bold")
a1.set_yticks(yy)
a1.set_yticklabels([f"{l}\n{int(n)} columns" for l, n in zip(ab.lab, ab.n_cols)], fontsize=8.2)
a1.set_xlim(0.615, 0.745)
a1.set_xlabel("mean out-of-fold AUC over the same 15 folds")
a1.set_title("Each step adds columns, not a bigger model", fontsize=9.6)
a1.grid(axis="y", visible=False)
feat = ab.auc.iloc[-2] - ab.auc.iloc[0]
blend = ab.auc.iloc[-1] - ab.auc.iloc[-2]
a1.text(0.6455, len(ab) - 1.0,
        f"+{feat:.4f} AUC from the columns,\n"
        f"{blend:+.4f} from the blend. Summarising\n"
        f"the driver and vehicle tables is\n"
        f"{ab.auc.iloc[2] - ab.auc.iloc[0]:+.4f} of it.",
        fontsize=8.3, color=INK, va="center", ha="left")

# ---------- right: what we rejected ----------
rej = pd.DataFrame({
    "lab": ["All 27 dropped candidates added back", "The 10 weakest candidates",
            "6 extra stable candidates", "POLICY_ID as a feature",
            "Call notes as explicit flags", "A time trend instead of two periods"],
    "d": [-0.0026, -0.0036, 0.0005, -0.0009, -0.0005, -0.00003],
    "sd": [0.0045, 0.0022, 0.0029, 0.0031, 0.0035, 0.0026]})
ry = np.arange(len(rej))[::-1]
a2.axvspan(-0.0028, 0.0028, color="#f1f4fa", zorder=1)
a2.barh(ry, rej.d, 0.56, color=[GREEN if v > 0 else ORANGE for v in rej.d], zorder=3)
a2.errorbar(rej.d, ry, xerr=rej.sd, fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2.5, zorder=4)
for y, v in zip(ry, rej.d):
    txt = "0.0000" if abs(v) < 0.0001 else f"{v:+.4f}"
    a2.text(v + (0.0004 if v > 0 else -0.0004), y + 0.32, txt,
            ha="left" if v > 0 else "right", va="bottom", fontsize=7.8, color=INK)
a2.axvline(0, color=INK, lw=1.0, zorder=5)
a2.set_yticks(ry); a2.set_yticklabels(rej.lab, fontsize=8.0)
a2.set_xlim(-0.0095, 0.0062)
a2.set_xlabel("paired change in AUC, with the SD of the per-fold difference\n"
              "shaded band = the typical fold-to-fold error, plus or minus 0.0028")
a2.set_title("Six changes we tested and dropped", fontsize=9.6)
a2.grid(axis="y", visible=False)

fig.savefig(FIG / "fig_a1_ablation.png")
fig.savefig(FIG / "fig_a1_ablation.pdf")
plt.close(fig)
im = plt.imread(FIG / "fig_a1_ablation.png")
print("saved fig_a1_ablation", im.shape[1], "x", im.shape[0])
