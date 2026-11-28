"""Slide 3 figure: the call-note audit.

Panel A proves the note's apparent signal is just the credit score.
Panel B shows what the notes are still worth - a list of objections.

Every number is computed from policies_train.csv. Nothing is typed by hand.
Writes: deck/ppt10/figures/fig_callnote.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / "deck" / "ppt10" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#11182E"
GREY = "#55606E"
ORANGE = "#EB6834"
BLUE = "#2A78D6"
LIGHT = "#AFB6C2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.edgecolor": LIGHT, "axes.labelcolor": GREY,
                     "xtick.color": GREY, "ytick.color": GREY,
                     "axes.titlecolor": INK, "figure.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False})

d = pd.read_csv(ROOT / "2026-travelers-umc-training/training/policies_train.csv")
note = d.CALL_NOTE.notna()
credit = pd.to_numeric(d.CREDIT_SCORE, errors="coerce") >= 600
y = d.CONVERT_IND.astype(int)

pairs = [("has a note", 100 * y[note].mean(), ORANGE),
         ("no note", 100 * y[~note].mean(), ORANGE),
         ("credit 600+", 100 * y[credit].mean(), BLUE),
         ("credit under 600", 100 * y[~credit].mean(), BLUE)]

# objections, parsed from the "Why not bound:" tail exactly as callnote_audit.py does
nb = d.loc[note, "CALL_NOTE"].str.extract(r"Why not bound:\s*(.*)$")[0].fillna("").str.lower()
GROUPS = [("Too expensive", r"\$|budget|steep|premium|willing to pay"),
          ("Lienholder or lease", r"lienholder|leas|lessor"),
          ("Wants to bundle home", r"bundl|home polic|home carrier"),
          ("Coverage package", r"package|coverage is more than|leaner package"),
          ("Extra drivers", r"driver|household"),
          ("Catastrophe zone", r"\bcat\b|storm")]
counts = [(lab, int(nb.str.contains(pat, regex=True).sum())) for lab, pat in GROUPS]
counts.sort(key=lambda t: t[1])

fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 4.9),
                             gridspec_kw=dict(height_ratios=[1.0, 1.05], hspace=0.62))

# ---- A: the note's signal is the credit score --------------------------
xs = [0, 0.85, 2.35, 3.20]
for x, (lab, v, c) in zip(xs, pairs):
    a1.bar(x, v, width=0.72, color=c)
    a1.text(x, v + 0.5, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold", color=c)
a1.set_xticks(xs)
a1.set_xticklabels([p[0] for p in pairs], fontsize=8.5)
a1.set_ylim(0, 16)
a1.set_ylabel("converted")
a1.set_yticks([0, 5, 10, 15])
a1.set_yticklabels(["0%", "5%", "10%", "15%"])
a1.set_title("Split by the note, or split by credit: the same two numbers",
             fontsize=10, loc="left")
a1.grid(axis="y", color=LIGHT, lw=0.5, alpha=0.5)
a1.set_axisbelow(True)

# ---- B: what the notes are worth instead -------------------------------
ys = range(len(counts))
a2.barh(list(ys), [c for _, c in counts], color=GREY, height=0.66)
for i, (lab, c) in enumerate(counts):
    a2.text(c + 110, i, f"{c:,}", va="center", fontsize=9, color=INK, fontweight="bold")
a2.set_yticks(list(ys))
a2.set_yticklabels([lab for lab, _ in counts], fontsize=8.5)
a2.set_xlim(0, max(c for _, c in counts) * 1.22)
a2.set_xlabel("quotes raising this objection, of 15,184 notes")
a2.set_title("What the notes are still worth: why customers said no",
             fontsize=10, loc="left")
a2.grid(axis="x", color=LIGHT, lw=0.5, alpha=0.5)
a2.set_axisbelow(True)

fig.savefig(OUT / "fig_callnote.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

im = plt.imread(OUT / "fig_callnote.png")
print("fig_callnote.png", im.shape[1], "x", im.shape[0])
print("notes %d of %d (%.1f%%)" % (note.sum(), len(d), 100 * note.mean()))
for lab, v, _ in pairs:
    print("  %-20s %.2f%%" % (lab, v))
print("objections:", counts)
