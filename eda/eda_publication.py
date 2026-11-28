"""Publication-standard EDA: target rates for categorical features, distributions for numeric features.

Outputs (eda/figures): PNG at 300 dpi + vector PDF for every figure.
Outputs (eda/tables):  categorical_tests.csv, numeric_quantiles.csv, numeric_tests.csv
All rates use the labeled data (train + validation, 29,496 quotes). Error bars = 95% Wilson intervals.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
from variable_selection.vs_common import load_features  # noqa: E402

FIG, TAB = HERE / "figures", HERE / "tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)

# ---------------- style (validated palette: blue / orange pass all CVD checks) ----------------
BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 110, "savefig.dpi": 300,
    "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.facecolor": "white",
    "figure.facecolor": "white",
})


def fix_pct(fig):
    """Percent axes: nice ticks; one decimal only when ticks are not whole percents (no duplicate labels)."""
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            if isinstance(axis.get_major_formatter(), mpl.ticker.PercentFormatter):
                loc = mpl.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])
                ticks = loc.tick_values(*lim)
                whole = all(abs(t * 100 - round(t * 100)) < 1e-9 for t in ticks)
                axis.set_major_locator(loc)
                axis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0 if whole else 1))


def money_log(axis):
    axis.axes.set_xscale("log")
    axis.set_major_locator(mpl.ticker.FixedLocator([1000, 2000, 5000, 10000, 20000, 50000]))
    axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"${v / 1000:g}k"))
    axis.set_minor_formatter(mpl.ticker.NullFormatter())


def save(fig, name):
    fix_pct(fig)
    fig.savefig(FIG / f"{name}.png"); fig.savefig(FIG / f"{name}.pdf"); plt.close(fig)
    print("saved", name, flush=True)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, c - h, c + h


# ---------------- data ----------------
X, y, H, lab, hp = load_features()
X = X.reset_index(drop=True)
lab = lab.reset_index(drop=True)
X["QUOTED_AMT"] = pd.to_numeric(lab.QUOTED_AMT, errors="coerce").values
dt = pd.to_datetime(lab.QUOTE_DT)
X["YEAR_MONTH"] = dt.dt.to_period("M").values
X["ERA"] = np.where(dt.dt.year >= 2017, "2017-18", "2015-16")
X["CAT_ZONE"] = X["CAT_ZONE"].astype("Int64")
X["MULTI_QUOTE_IND"] = X["MULTI_QUOTE_IND"].map({0: "No", 1: "Yes"})
X["EDU_BAND"] = pd.cut(X["EDU_SHARE"], [-0.01, 0, 0.4999, 0.5, 0.9999, 1.0],
                       labels=["0", "<0.5", "0.5", ">0.5", "1"]).astype(str)
X["y"] = y
BASE = y.mean()
N = len(y)
SUB = f"n = {N:,} labeled quotes; overall conversion {BASE:.1%}; bars = 95% Wilson intervals"


def rate_table(col, order=None, top=None):
    g = X.groupby(col, observed=True)["y"].agg(["sum", "count"])
    if top and len(g) > top:  # fold rare levels into Other
        keep = g.sort_values("count", ascending=False).index[:top]
        lev = X[col].where(X[col].isin(keep), "Other")
        g = X.assign(_l=lev).groupby("_l")["y"].agg(["sum", "count"])
    p, lo, hi = wilson(g["sum"], g["count"])
    t = pd.DataFrame({"rate": p, "lo": lo, "hi": hi, "n": g["count"]})
    return t.loc[order] if order is not None else t.sort_values("rate")


def cat_test(col):
    ct = pd.crosstab(X[col], X.y)
    chi2, pval, dof, _ = stats.chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    return chi2, dof, pval, v


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def dot_panel(ax, t, title, label_fmt=str, show_n=True):
    """Horizontal dot plot of conversion rate with 95% CI, overall rate as a dashed reference."""
    yy = np.arange(len(t))
    ax.hlines(yy, t.lo, t.hi, color=BLUE, lw=1.6)
    ax.plot(t.rate, yy, "o", color=BLUE, ms=5, mec="white", mew=0.8, zorder=3)
    ax.axvline(BASE, color=INK2, ls="--", lw=0.9)
    ax.set_yticks(yy, [label_fmt(i) for i in t.index])
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left")
    if show_n:
        xmax = max(t.hi.max(), BASE) * 1.02
        for i, n in zip(yy, t.n):
            ax.annotate(f"n={n:,}", (1, i), xycoords=("axes fraction", "data"), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7, color=INK2)
        ax.set_xlim(right=xmax)


# ======================================================================
# Q1-Q5: one figure per business question (categorical)
# ======================================================================
QUESTIONS = [
    ("fig01_state", "STATE_CD", "Q1. Is the conversion rate consistent across states?", None),
    ("fig02_channel", "QUOTE_CHANNEL", "Q2. Does conversion differ across quote channels?", None),
    ("fig04_home_policy", "HOME_POLICY_IND", "Q4. Customers with vs without a home policy", None),
    ("fig05_discount", "DISCOUNT_IND", "Q5. Do discounts correspond to higher conversion?", None),
]
cat_rows = []
for fname, col, title, order in QUESTIONS:
    t = rate_table(col, order)
    chi2, dof, pval, v = cat_test(col)
    fig, ax = plt.subplots(figsize=(6.0, 0.35 * len(t) + 1.4))
    dot_panel(ax, t, title)
    ax.set_xlabel("Conversion rate")
    ax.annotate(f"Chi-square({dof}) = {chi2:.1f}, {fmt_p(pval)}, Cramér's V = {v:.3f}. Dashed line = overall "
                f"{BASE:.1%}. Bars = 95% Wilson intervals.", (0, 0), xycoords="axes fraction", xytext=(0, -42),
                textcoords="offset points", va="top", fontsize=7, color=INK2)
    save(fig, fname)

# ======================================================================
# Q3: year and month
# ======================================================================
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), gridspec_kw={"width_ratios": [1, 1.4, 2.6]})
t = rate_table("QUOTE_YEAR", order=sorted(X.QUOTE_YEAR.unique()))
ax = axes[0]
ax.errorbar(t.index.astype(str), t.rate, yerr=[t.rate - t.lo, t.hi - t.rate], fmt="o-", color=BLUE, lw=2, ms=6,
            capsize=0, mec="white")
ax.set_title("a. By quote year", loc="left"); ax.set_ylabel("Conversion rate")
ax.set_xticks(range(len(t)), [f"{yr}\nn={n:,}" for yr, n in zip(t.index, t.n)])
t = rate_table("QUOTE_MONTH", order=list(range(1, 13)))
ax = axes[1]
ax.errorbar(t.index, t.rate, yerr=[t.rate - t.lo, t.hi - t.rate], fmt="o-", color=BLUE, lw=2, ms=5, mec="white")
ax.set_xticks(range(1, 13), list("JFMAMJJASOND")); ax.set_title("b. By calendar month (all years)", loc="left")
ym = X.groupby("YEAR_MONTH")["y"].agg(["mean", "count"])
ax = axes[2]
xs = ym.index.to_timestamp()
ax.plot(xs, ym["mean"], color=BLUE, lw=1.2, alpha=0.5, label="Monthly rate")
ax.plot(xs, ym["mean"].rolling(6, center=True, min_periods=3).mean(), color=BLUE, lw=2.2, label="6-month moving average")
ax.axvline(pd.Timestamp("2017-01-01"), color=ORANGE, lw=1.4, ls="--")
ax.annotate("1 Jan 2017\nregime break", (pd.Timestamp("2017-01-01"), ax.get_ylim()[1]), xytext=(4, -4),
            textcoords="offset points", va="top", fontsize=7, color=INK)
ax.set_title("c. Monthly trend", loc="left"); ax.legend(loc="lower left")
for a in axes:
    a.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
chi_y = cat_test("QUOTE_YEAR"); chi_m = cat_test("QUOTE_MONTH")
fig.suptitle("Q3. Does conversion change by quote year or month?", x=0.0, ha="left", fontweight="bold", fontsize=10)
fig.text(0.0, -0.06, f"Year: Chi-square({chi_y[1]}) = {chi_y[0]:.1f}, {fmt_p(chi_y[2])}, V = {chi_y[3]:.3f}.   "
         f"Month: Chi-square({chi_m[1]}) = {chi_m[0]:.1f}, {fmt_p(chi_m[2])}, V = {chi_m[3]:.3f}.   Bars = 95% Wilson intervals.",
         fontsize=7, color=INK2)
fig.tight_layout()
save(fig, "fig03_year_month")

# quote volume by month (separate chart, never a second y-axis)
fig, ax = plt.subplots(figsize=(6.5, 2.4))
ax.bar(xs, ym["count"], width=25, color=BLUE)
ax.axvline(pd.Timestamp("2017-01-01"), color=ORANGE, lw=1.4, ls="--")
ax.set_title("Quote volume per month", loc="left"); ax.set_ylabel("Quotes")
ax.grid(axis="x", visible=False)
save(fig, "fig03b_quote_volume")

# ======================================================================
# Q6: quoted premium
# ======================================================================
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
X["PREM_DEC"] = pd.qcut(X.QUOTED_AMT, 10)
ax = axes[0]
mids = X.groupby("PREM_DEC", observed=True).QUOTED_AMT.median()
t = rate_table("PREM_DEC", order=mids.index)
ax.errorbar(mids.values, t.rate, yerr=[t.rate - t.lo, t.hi - t.rate], fmt="o-", color=BLUE, lw=2, ms=5, mec="white")
ax.set_xlabel("Quoted premium, decile median (log scale)"); ax.set_ylabel("Conversion rate")
ax.set_title("a. All quotes, by premium decile", loc="left")
ax = axes[1]
for era, c in [("2015-16", BLUE), ("2017-18", ORANGE)]:
    s = X[X.ERA == era]
    dec = pd.qcut(s.QUOTED_AMT, 10)
    g = s.groupby(dec, observed=True).agg(m=("QUOTED_AMT", "median"), k=("y", "sum"), n=("y", "count"))
    p, lo, hi = wilson(g.k, g.n)
    ax.errorbar(g.m, p, yerr=[p - lo, hi - p], fmt="o-", color=c, lw=2, ms=5, mec="white", label=era)
    ax.annotate(era, (g.m.iloc[-1], p.iloc[-1]), xytext=(5, 0), textcoords="offset points", va="center",
                fontsize=8, color=INK)
ax.set_xlabel("Quoted premium, decile median (log scale)"); ax.set_title("b. Split by era", loc="left")
ax.legend(loc="upper right")
for a in axes:
    a.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    money_log(a.xaxis)
rho = stats.spearmanr(X.QUOTED_AMT, X.y, nan_policy="omit")
fig.suptitle("Q6. How does conversion vary with the quoted premium?", x=0.0, ha="left", fontweight="bold", fontsize=10)
fig.text(0.0, -0.05, f"Deciles of quoted premium. Spearman rho (premium, converted) = {rho.statistic:.3f}, {fmt_p(rho.pvalue)}. "
         "Bars = 95% Wilson intervals.", fontsize=7, color=INK2)
fig.tight_layout()
save(fig, "fig06_premium")

# ======================================================================
# Target-rate comparison for every important categorical feature
# ======================================================================
CATS = [("STATE_CD", "State", None, None), ("QUOTE_CHANNEL", "Quote channel", None, None),
        ("HOME_POLICY_IND", "Home policy", None, None), ("DISCOUNT_IND", "Discount", None, None),
        ("COV_PKG_TYPE", "Coverage package", None, None), ("PRIOR_CARRIER_GRP", "Prior carrier", None, None),
        ("CAT_ZONE", "Catastrophe zone", "ordered", None), ("PRIMARY_PARKING", "Primary parking", None, None),
        ("DRIVER_X_VEH_ROWS_GROUP", "Drivers x listed cars", None, None), ("PRIMARY_MAKE", "Primary vehicle make", None, 12),
        ("MULTI_QUOTE_IND", "Multi-quote shopper", None, None), ("ERA", "Era", None, None)]
fig, axes = plt.subplots(4, 3, figsize=(10, 13))
for ax, (col, label, kind, top) in zip(axes.ravel(), CATS):
    order = sorted(X[col].dropna().unique()) if kind == "ordered" else None
    t = rate_table(col, order, top)
    chi2, dof, pval, v = cat_test(col)
    dot_panel(ax, t, label, show_n=False)
    ax.set_title(f"{label}\nV = {v:.3f}, {fmt_p(pval)}", loc="left", fontsize=9)
    ax.tick_params(axis="y", labelsize=7)
    cat_rows.append(dict(feature=col, label=label, levels=X[col].nunique(), chi2=round(chi2, 1), dof=dof, p_value=pval,
                         cramers_v=round(v, 4), min_rate=round(t.rate.min(), 4), max_rate=round(t.rate.max(), 4)))
fig.suptitle("Conversion rate by level, every important categorical feature", x=0.0, ha="left", fontweight="bold")
fig.text(0.0, -0.01, f"{SUB}. Dashed line = overall rate. V = Cramér's V (effect size); with n this large, "
         "small p-values are expected, so compare V.", fontsize=7, color=INK2)
fig.tight_layout()
save(fig, "fig07_categorical_target_rates")
pd.DataFrame(cat_rows).sort_values("cramers_v", ascending=False).to_csv(TAB / "categorical_tests.csv", index=False)

# ======================================================================
# Numeric features: density, box plots, quantile summaries, decile target rates
# ======================================================================
NUMS = [("QUOTED_AMT", "Quoted premium ($)"), ("CREDIT_SCORE", "Credit score"), ("AGE_MEAN", "Mean driver age"),
        ("AGE_MIN", "Youngest driver age"), ("AGE_MAX", "Oldest driver age"), ("EDU_SHARE", "Share of drivers with high education"),
        ("SAFETY_RATING_MEAN", "Mean driver safety rating"), ("ACCIDENT_FREE_MIN", "Min accident-free years"),
        ("COMMUTE_MEAN", "Mean daily commute (miles)"), ("MILEAGE_MEAN", "Mean annual mileage"),
        ("VEH_AGE_MEAN", "Mean vehicle age"), ("VEH_SAFETY_MEAN", "Mean vehicle safety score"),
        ("VEH_ROWS", "Listed vehicles"), ("NUM_DRIVERS", "Drivers"), ("PRIOR_CLAIMS_CNT", "Prior claims"),
        ("DAYS_TO_FOLLOWUP", "Days to follow-up")]
CLS = [(0, "Not converted", ORANGE), (1, "Converted", BLUE)]

# density plots (continuous only; discrete counts shown as share bars)
fig, axes = plt.subplots(4, 4, figsize=(11, 10))
for ax, (col, label) in zip(axes.ravel(), NUMS):
    s = X[[col, "y"]].dropna()
    vals = s[col].astype(float)
    if col == "EDU_SHARE":
        levels = ["0", "<0.5", "0.5", ">0.5", "1"]; w = 0.38
        band = X.loc[s.index, "EDU_BAND"]
        for j, (k, name, c) in enumerate(CLS):
            share = band[s.y == k].value_counts(normalize=True).reindex(levels, fill_value=0)
            ax.bar(np.arange(len(levels)) + (j - 0.5) * w, share, width=w - 0.04, color=c, label=name)
        ax.set_xticks(range(len(levels)), levels)
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0)); ax.grid(axis="x", visible=False)
    elif vals.nunique() <= 12:
        levels = np.sort(vals.unique()); w = 0.38
        for j, (k, name, c) in enumerate(CLS):
            share = vals[s.y == k].value_counts(normalize=True).reindex(levels, fill_value=0)
            ax.bar(np.arange(len(levels)) + (j - 0.5) * w, share, width=w - 0.04, color=c, label=name)
        ax.set_xticks(range(len(levels)), [f"{l:g}" for l in levels])
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0)); ax.grid(axis="x", visible=False)
    else:
        lo, hi = np.nanpercentile(vals, [0.5, 99.5])
        logx = col == "QUOTED_AMT"
        grid = np.geomspace(lo, hi, 300) if logx else np.linspace(lo, hi, 300)
        for k, name, c in CLS:
            v = vals[s.y == k]; v = v[(v >= lo) & (v <= hi)]
            kde = stats.gaussian_kde(np.log(v) if logx else v)
            ax.plot(grid, kde(np.log(grid) if logx else grid), color=c, lw=2, label=name)
            ax.axvline(v.median(), color=c, lw=1, ls=":")
        ax.set_yticks([])
        if logx:
            money_log(ax.xaxis)
    ax.set_title(label, loc="left", fontsize=9)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.0))
fig.suptitle("Distribution by outcome: converted vs not converted", x=0.0, ha="left", fontweight="bold")
fig.text(0.0, -0.01, "Continuous features: kernel density (each class scaled to area 1), dotted lines = class medians, "
         "0.5-99.5 percentile range shown. Discrete features: share of each class at each value.", fontsize=7, color=INK2)
fig.tight_layout()
save(fig, "fig08_numeric_density")

# box plots
fig, axes = plt.subplots(4, 4, figsize=(11, 10))
for ax, (col, label) in zip(axes.ravel(), NUMS):
    data = [X.loc[X.y == k, col].dropna().astype(float) for k, _, _ in CLS]
    if col == "QUOTED_AMT":  # box drawn on log10 values so whiskers are symmetric in log space
        data = [np.log10(d.clip(lower=1)) for d in data]
    bp = ax.boxplot(data, vert=False, widths=0.55, showfliers=False, patch_artist=True,
                    medianprops=dict(color="white", lw=1.6), whiskerprops=dict(color=INK2, lw=1),
                    capprops=dict(color=INK2, lw=1))
    for patch, (_, _, c) in zip(bp["boxes"], CLS):
        patch.set_facecolor(c); patch.set_edgecolor(c)
    ax.set_yticks([1, 2], ["Not conv.", "Converted"]); ax.grid(axis="y", visible=False)
    if col == "QUOTED_AMT":
        tv = [500, 1000, 2000, 5000, 10000, 20000, 50000]
        ax.set_xticks(np.log10(tv), [f"${v / 1000:g}k" for v in tv])
        ax.set_xlabel("log scale", fontsize=7, color=INK2)
    ax.set_title(label, loc="left", fontsize=9)
fig.suptitle("Box plots by outcome (box = 25th-75th percentile, line = median, whiskers = 1.5 IQR)", x=0.0, ha="left",
             fontweight="bold")
fig.tight_layout()
save(fig, "fig09_numeric_boxplots")

# decile target rates for numeric features
fig, axes = plt.subplots(4, 4, figsize=(11, 10), sharey=True)
for ax, (col, label) in zip(axes.ravel(), NUMS):
    s = X[[col, "y"]].dropna(); vals = s[col].astype(float)
    if col == "EDU_SHARE":
        levels = ["0", "<0.5", "0.5", ">0.5", "1"]
        g = s.groupby(X.loc[s.index, "EDU_BAND"]).agg(k=("y", "sum"), n=("y", "count")).reindex(levels)
        p, lo, hi = wilson(g.k, g.n)
        ax.errorbar(range(len(levels)), p, yerr=[p - lo, hi - p], fmt="o-", color=BLUE, lw=1.8, ms=4, mec="white")
        ax.set_xticks(range(len(levels)), levels)
        ax.axhline(BASE, color=INK2, ls="--", lw=0.9)
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
        ax.set_title(label, loc="left", fontsize=9)
        continue
    b = vals if vals.nunique() <= 12 else pd.qcut(vals, 10, duplicates="drop")
    g = s.groupby(b, observed=True).agg(m=(col, "median"), k=("y", "sum"), n=("y", "count"))
    g = g[g.n >= 50]
    p, lo, hi = wilson(g.k, g.n)
    ax.errorbar(g.m.astype(float), p, yerr=[p - lo, hi - p], fmt="o-", color=BLUE, lw=1.8, ms=4, mec="white")
    if col == "QUOTED_AMT":
        money_log(ax.xaxis)
    ax.axhline(BASE, color=INK2, ls="--", lw=0.9)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    ax.set_title(label, loc="left", fontsize=9)
fig.suptitle("Conversion rate across the range of each numeric feature", x=0.0, ha="left", fontweight="bold")
fig.text(0.0, -0.01, "Continuous features: deciles (x = decile median). Discrete: each value with n >= 50. "
         "Bars = 95% Wilson intervals; dashed line = overall rate.", fontsize=7, color=INK2)
fig.tight_layout()
save(fig, "fig10_numeric_target_rates")

# quantile summaries + tests
q_rows, t_rows = [], []
for col, label in NUMS:
    for k, name, _ in CLS:
        v = X.loc[X.y == k, col].dropna().astype(float)
        q_rows.append(dict(feature=col, outcome=name, n=len(v), mean=v.mean(), sd=v.std(),
                           **{f"p{q}": v.quantile(q / 100) for q in [5, 25, 50, 75, 95]}))
    a = X.loc[X.y == 1, col].dropna().astype(float); b = X.loc[X.y == 0, col].dropna().astype(float)
    u = stats.mannwhitneyu(a, b)
    t_rows.append(dict(feature=col, label=label, median_converted=a.median(), median_not=b.median(),
                       mann_whitney_p=u.pvalue, auc_effect=round(u.statistic / (len(a) * len(b)), 4)))
pd.DataFrame(q_rows).round(3).to_csv(TAB / "numeric_quantiles.csv", index=False)
pd.DataFrame(t_rows).sort_values("auc_effect").to_csv(TAB / "numeric_tests.csv", index=False)
print(pd.DataFrame(cat_rows).sort_values("cramers_v", ascending=False)[["feature", "cramers_v", "min_rate", "max_rate", "p_value"]].to_string())
print(pd.DataFrame(t_rows)[["feature", "median_converted", "median_not", "auc_effect", "mann_whitney_p"]].round(4).to_string())
for col in ["STATE_CD", "QUOTE_CHANNEL", "HOME_POLICY_IND", "DISCOUNT_IND", "QUOTE_YEAR"]:
    print(col, rate_table(col).round(4)[["rate", "n"]].to_dict("index"))
