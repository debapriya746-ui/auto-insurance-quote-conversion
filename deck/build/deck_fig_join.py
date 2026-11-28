"""Slide 2 figure: how the three tables are joined, shown on one real quote.

Nothing is typed by hand. Every number is read from the raw files and from
build_features(), so the picture is the code's own output.

Writes: deck/ppt10/figures/fig_join_example.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, Rectangle

ROOT = Path(__file__).resolve().parents[2]
from variable_selection.vs_common import build_features, load_raw  # noqa: E402

OUT = ROOT / "deck" / "ppt10" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#11182E"
GREY = "#55606E"
ORANGE = "#EB6834"
LIGHT = "#AFB6C2"
PANEL = "#F1F4FA"
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white"})

PID = "policy_10011"

# ---------------------------------------------------------------- read the real rows
lab, hp, drv, veh = load_raw()
d = drv[drv.POLICY_ID == PID].reset_index(drop=True)
v = veh[veh.POLICY_ID == PID].sort_values("CAR_NO").reset_index(drop=True)
pol = lab[lab.POLICY_ID == PID].iloc[0]

feat = build_features(lab, drv, veh)
feat.index = lab.POLICY_ID.values
f = feat.loc[PID]

n_d, n_v = len(d), len(v)
assert n_d == 3 and n_v == 4, (n_d, n_v)
ages = [int(a) for a in d.DRIVER_AGE]
vages = [int(a) for a in v.VEHICLE_AGE]
n_edu = int(d.HIGH_EDU_IND.sum())

# ---------------------------------------------------------------- the panels
drv_rows = [(str(int(r.DRIVER_AGE)),
             "degree" if r.HIGH_EDU_IND == 1 else "none",
             str(r.LIVING_STATUS))
            for r in d.itertuples()]
veh_rows = [(str(int(r.CAR_NO)),
             str(r.MAKE_MODEL).split(":")[0].strip().title(),
             str(int(r.VEHICLE_AGE)),
             f"{int(r.ANNUAL_MILEAGE):,}")
            for r in v.itertuples()]

out_rows = [
    ("AGE_MEAN", f"{f.AGE_MEAN:.1f}", f"({' + '.join(map(str, ages))}) / {n_d}"),
    ("AGE_MIN", f"{int(f.AGE_MIN)}", "youngest driver"),
    ("AGE_MAX", f"{int(f.AGE_MAX)}", "oldest driver"),
    ("EDU_SHARE", f"{f.EDU_SHARE:.2f}", f"{n_edu} of {n_d} has a degree"),
    ("VEH_ROWS", f"{int(f.VEH_ROWS)}", "cars actually listed"),
    ("VEH_AGE_MEAN", f"{f.VEH_AGE_MEAN:.2f}", f"({' + '.join(map(str, vages))}) / {n_v}"),
    ("MILEAGE_MEAN", f"{f.MILEAGE_MEAN:,.0f}", f"{n_v} mileages averaged"),
]

# ---------------------------------------------------------------- draw
fig, ax = plt.subplots(figsize=(12.0, 3.35))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

TTL, HDR, BODY = 11.5, 8.5, 10.5


def rule(x0, x1, y):
    ax.plot([x0, x1], [y, y], color=LIGHT, lw=0.6, zorder=1)


# ---- left: the raw rows -------------------------------------------------
ax.text(0.00, 0.975, f"What the files hold for quote {PID}",
        fontsize=TTL, fontweight="bold", color=INK, va="top")

ax.text(0.00, 0.870, f"Driver table  ·  {n_d} rows", fontsize=HDR + 0.5,
        fontweight="bold", color=GREY, va="top")
for lx, lab_ in ((0.015, "AGE"), (0.090, "EDUCATION"), (0.230, "LIVES")):
    ax.text(lx, 0.790, lab_, fontsize=HDR, color=LIGHT, va="top")
rule(0.00, 0.40, 0.738)
for i, (a, e, s) in enumerate(drv_rows):
    yy = 0.712 - i * 0.072
    ax.text(0.015, yy, a, fontsize=BODY, color=INK, va="top", fontweight="bold")
    ax.text(0.090, yy, e, fontsize=BODY, color=GREY, va="top")
    ax.text(0.230, yy, s, fontsize=BODY, color=GREY, va="top")

ax.text(0.00, 0.468, f"Vehicle table  ·  {n_v} rows", fontsize=HDR + 0.5,
        fontweight="bold", color=GREY, va="top")
for lx, lab_ in ((0.015, "CAR"), (0.075, "MAKE"), (0.225, "AGE"), (0.295, "MILES/YEAR")):
    ax.text(lx, 0.388, lab_, fontsize=HDR, color=LIGHT, va="top")
rule(0.00, 0.40, 0.336)
for i, (c, mk, a, ml) in enumerate(veh_rows):
    yy = 0.310 - i * 0.072
    ax.text(0.015, yy, c, fontsize=BODY, color=GREY, va="top")
    ax.text(0.075, yy, mk, fontsize=BODY, color=GREY, va="top")
    ax.text(0.225, yy, a, fontsize=BODY, color=INK, va="top", fontweight="bold")
    ax.text(0.295, yy, ml, fontsize=BODY, color=INK, va="top", fontweight="bold")

# ---- middle: the arrow --------------------------------------------------
ax.add_patch(FancyArrow(0.408, 0.56, 0.072, 0, width=0.012, head_width=0.045,
                        head_length=0.022, length_includes_head=True,
                        color=ORANGE, zorder=3))
ax.text(0.444, 0.635, "group by quote", fontsize=HDR + 0.5, color=ORANGE,
        ha="center", va="bottom", fontweight="bold")
ax.text(0.444, 0.505, "then summarise", fontsize=HDR + 0.5, color=ORANGE,
        ha="center", va="top", fontweight="bold")

# ---- right: the single row ---------------------------------------------
ax.add_patch(Rectangle((0.512, 0.035), 0.488, 0.915, facecolor=PANEL,
                       edgecolor="none", zorder=0))
ax.text(0.534, 0.975, f"The row it becomes  ·  {n_d + n_v} rows in, 1 row out",
        fontsize=TTL, fontweight="bold", color=INK, va="top")
for lx, lab_ in ((0.534, "COLUMN"), (0.723, "VALUE"), (0.806, "HOW IT IS WORKED OUT")):
    ax.text(lx, 0.862, lab_, fontsize=HDR, color=LIGHT, va="top")
rule(0.534, 0.986, 0.810)
for i, (col, val, how) in enumerate(out_rows):
    yy = 0.778 - i * 0.104
    hot = col == "VEH_ROWS"
    ax.text(0.534, yy, col, fontsize=BODY, color=ORANGE if hot else GREY, va="top")
    ax.text(0.723, yy, val, fontsize=BODY, color=ORANGE if hot else INK, va="top",
            fontweight="bold")
    ax.text(0.806, yy, how, fontsize=BODY, color=GREY, va="top")

ax.text(0.723, 0.778 - 4 * 0.104 - 0.050,
        f"the policy record says {int(pol.TOTAL_NUM_VEH)}", fontsize=HDR + 0.5,
        color=ORANGE, va="top", style="italic")

fig.tight_layout(pad=0.2)
fig.savefig(OUT / "fig_join_example.png", dpi=200, bbox_inches="tight",
            facecolor="white")
plt.close(fig)

im = plt.imread(OUT / "fig_join_example.png")
print("fig_join_example.png", im.shape[1], "x", im.shape[0])
print("ages", ages, "-> mean", f.AGE_MEAN, "min", f.AGE_MIN, "max", f.AGE_MAX)
print("edu", n_edu, "of", n_d, "-> share", round(float(f.EDU_SHARE), 4))
print("veh rows", int(f.VEH_ROWS), "policy TOTAL_NUM_VEH", int(pol.TOTAL_NUM_VEH))
print("bought?", int(pol.CONVERT_IND), " raw-join rows:", n_d * n_v)
