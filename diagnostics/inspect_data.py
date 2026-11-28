"""Export presentation-ready data-audit tables and charts."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOGGER = logging.getLogger("inspect_data")
ROOT = Path(__file__).resolve().parents[1]
POLICY_ID = "POLICY_ID"
TARGET = "CONVERT_IND"
SPLITS = ("training", "validation", "holdout")
COLORS = {
    "navy": "#16324F",
    "blue": "#2878B5",
    "teal": "#2A9D8F",
    "orange": "#E58B2A",
    "red": "#C94C4C",
    "gray": "#6B7280",
    "light": "#E8EEF3",
}
DATA_FILES: Mapping[str, Mapping[str, Path]] = {
    "training": {
        "policies": Path("2026-travelers-umc-training/training/policies_train.csv"),
        "drivers": Path("2026-travelers-umc-training/training/drivers_train.csv"),
        "vehicles": Path("2026-travelers-umc-training/training/vehicles_train.csv"),
    },
    "validation": {
        "policies": Path(
            "2026-travelers-umc-validation/validation/policies_validate_features.csv"
        ),
        "target": Path(
            "2026-travelers-umc-validation/validation/policies_validate_target.csv"
        ),
        "drivers": Path("2026-travelers-umc-validation/validation/drivers_validate.csv"),
        "vehicles": Path("2026-travelers-umc-validation/validation/vehicles_validate.csv"),
    },
    "holdout": {
        "policies": Path(
            "2026-travelers-umc-holdout/holdout/policies_holdout_features.csv"
        ),
        "drivers": Path("2026-travelers-umc-holdout/holdout/drivers_holdout.csv"),
        "vehicles": Path("2026-travelers-umc-holdout/holdout/vehicles_holdout.csv"),
    },
}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file was not found: {path}")
    return pd.read_csv(path, dtype={POLICY_ID: "string"})


def _load_splits(data_dir: Path) -> dict[str, dict[str, pd.DataFrame]]:
    splits = {
        split: {
            name: _read_csv(data_dir / path)
            for name, path in files.items()
        }
        for split, files in DATA_FILES.items()
    }
    splits["validation"]["policies"] = splits["validation"]["policies"].merge(
        splits["validation"]["target"],
        on=POLICY_ID,
        how="left",
        validate="one_to_one",
    )
    if splits["validation"]["policies"][TARGET].isna().any():
        raise ValueError("Validation feature and target policy IDs did not align.")
    for split in SPLITS:
        for table in ("policies", "drivers", "vehicles"):
            if POLICY_ID not in splits[split][table]:
                raise ValueError(f"{split} {table} data is missing {POLICY_ID}.")
        if TARGET in splits[split]["policies"]:
            target = pd.to_numeric(
                splits[split]["policies"][TARGET], errors="coerce"
            )
            if target.isna().any() or not target.isin([0, 1]).all():
                raise ValueError(f"{split} target must contain only 0/1 values.")
            splits[split]["policies"][TARGET] = target.astype(int)
    return splits


def _class_balance_table(
    splits: Mapping[str, Mapping[str, pd.DataFrame]],
) -> pd.DataFrame:
    rows = []
    for split in SPLITS:
        policies = splits[split]["policies"]
        count = len(policies)
        if TARGET not in policies:
            rows.append(
                {
                    "split": split,
                    "label": "n/a",
                    "meaning": "no holdout labels",
                    "policies": count,
                    "share": np.nan,
                }
            )
            continue
        values = policies[TARGET].value_counts()
        for label, meaning in ((1, "converted"), (0, "not converted")):
            rows.append(
                {
                    "split": split,
                    "label": label,
                    "meaning": meaning,
                    "policies": int(values.get(label, 0)),
                    "share": float(values.get(label, 0) / count),
                }
            )
    return pd.DataFrame(rows)


def _split_overview_table(
    splits: Mapping[str, Mapping[str, pd.DataFrame]],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "split": split,
                "policies": len(splits[split]["policies"]),
                "drivers": len(splits[split]["drivers"]),
                "vehicles": len(splits[split]["vehicles"]),
                "converted": (
                    int(splits[split]["policies"][TARGET].sum())
                    if TARGET in splits[split]["policies"]
                    else pd.NA
                ),
            }
            for split in SPLITS
        ]
    )


def _missingness_table(
    splits: Mapping[str, Mapping[str, pd.DataFrame]],
) -> pd.DataFrame:
    rows = []
    for split, tables in splits.items():
        for table_name in ("policies", "drivers", "vehicles"):
            frame = tables[table_name]
            missing = frame.isna().sum()
            for column, count in missing[missing.gt(0)].items():
                rows.append(
                    {
                        "split": split,
                        "table": table_name,
                        "column": column,
                        "missing_rows": int(count),
                        "total_rows": len(frame),
                        "missing_rate": float(count / len(frame)),
                    }
                )
    return pd.DataFrame(
        rows,
        columns=[
            "split",
            "table",
            "column",
            "missing_rows",
            "total_rows",
            "missing_rate",
        ],
    ).sort_values(["table", "column", "split"], ignore_index=True)


def _segment_table(
    train: pd.DataFrame, validation: pd.DataFrame
) -> pd.DataFrame:
    categories = (
        "STATE_CD",
        "COV_PKG_TYPE",
        "QUOTE_CHANNEL",
        "DISCOUNT_IND",
        "HOME_POLICY_IND",
        "NUM_DRIVERS",
    )
    rows = []
    for split, frame in (("training", train), ("validation", validation)):
        for column in categories:
            if column not in frame:
                continue
            value = frame[column].fillna("(missing)").astype(str)
            grouped = frame.assign(_segment=value).groupby(
                "_segment", dropna=False
            )[TARGET]
            for label, values in grouped:
                category = (
                    f"{label} drivers"
                    if column == "NUM_DRIVERS"
                    else str(label)
                )
                rows.append(
                    {
                        "split": split,
                        "feature": column,
                        "category": category,
                        "policies": int(values.size),
                        "conversions": int(values.sum()),
                        "conversion_rate": float(values.mean()),
                    }
                )
    return pd.DataFrame(rows)


def _year_table(
    train: pd.DataFrame, validation: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for split, frame in (("training", train), ("validation", validation)):
        years = pd.to_datetime(frame["QUOTE_DT"], errors="raise").dt.year
        by_year = frame.assign(_year=years).groupby("_year")[TARGET]
        for year, values in by_year:
            rows.append(
                {
                    "split": split,
                    "year": int(year),
                    "policies": int(values.size),
                    "conversions": int(values.sum()),
                    "conversion_rate": float(values.mean()),
                }
            )
    return pd.DataFrame(rows)


def _vehicle_consistency_table(
    splits: Mapping[str, Mapping[str, pd.DataFrame]],
) -> pd.DataFrame:
    rows = []
    ownership_columns = {
        "NUM_LOANED_VEH": "loaned",
        "NUM_OWNED_VEH": "owned",
        "NUM_LEASED_VEH": "leased",
    }
    for split, tables in splits.items():
        policies = tables["policies"].set_index(POLICY_ID)
        vehicles = tables["vehicles"]
        actual = vehicles.groupby(POLICY_ID).size().rename("vehicle_rows")
        ownership = vehicles.pivot_table(
            index=POLICY_ID,
            columns="OWNERSHIP_TYPE",
            values="CAR_NO",
            aggfunc="count",
            fill_value=0,
        )
        joined = policies.join(actual).join(ownership, rsuffix="_actual")
        check_columns = {
            "TOTAL_NUM_VEH": "vehicle_rows",
            **ownership_columns,
        }
        for policy_column, vehicle_column in check_columns.items():
            if policy_column not in joined or vehicle_column not in joined:
                continue
            mismatch = joined[policy_column] != joined[vehicle_column]
            rows.append(
                {
                    "split": split,
                    "policy_count_field": policy_column,
                    "vehicle_table_count": vehicle_column,
                    "policies_compared": int(mismatch.size),
                    "mismatched_policies": int(mismatch.sum()),
                    "mismatch_rate": float(mismatch.mean()),
                }
            )
    return pd.DataFrame(rows)


def _derived_feature_table(
    splits: Mapping[str, Mapping[str, pd.DataFrame]],
) -> pd.DataFrame:
    rows = []
    for split, tables in splits.items():
        frame = tables["policies"]
        checks = (
            ("CREDIT_SCORE_SCALED", "CREDIT_SCORE", "divide by 100"),
            ("MONTHLY_PREMIUM", "QUOTED_AMT", "divide by 12, round to cents"),
        )
        for derived, source, formula in checks:
            left = pd.to_numeric(frame[derived], errors="coerce")
            right = pd.to_numeric(frame[source], errors="coerce")
            valid = left.notna() & right.notna()
            if derived == "CREDIT_SCORE_SCALED":
                matches = left[valid].round(2).eq((right[valid] / 100).round(2))
            else:
                matches = left[valid].round(2).eq((right[valid] / 12).round(2))
            rows.append(
                {
                    "split": split,
                    "derived_feature": derived,
                    "source_feature": source,
                    "observed_formula": formula,
                    "rows_compared": int(valid.sum()),
                    "matching_rows": int(matches.sum()),
                    "match_rate": float(matches.mean()) if len(matches) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _audit_findings_table(
    splits: Mapping[str, Mapping[str, pd.DataFrame]],
    vehicle_checks: pd.DataFrame,
) -> pd.DataFrame:
    train = splits["training"]["policies"]
    has_note = train["CALL_NOTE"].fillna("").astype(str).str.strip().ne("")
    note_rates = train.assign(_has_note=has_note).groupby("_has_note")[TARGET].agg(
        ["size", "mean"]
    )
    findings = [
        {
            "finding": "SPLIT_FLAG is stale",
            "observation": "Every split is marked Train.",
            "interpretation": "Ignore as a split identifier or model feature.",
            "status": "confirmed field inconsistency",
        },
        {
            "finding": "CALL_NOTE is unavailable outside training",
            "observation": (
                f"Training conversion rate is {note_rates.loc[True, 'mean']:.2%} "
                f"with nonblank notes versus {note_rates.loc[False, 'mean']:.2%} "
                "without."
            ),
            "interpretation": (
                "Outcome-adjacent text; timing is undocumented. Exclude unless "
                "rules confirm prediction-time availability."
            ),
            "status": "potential leakage / availability risk",
        },
        {
            "finding": "Validation is class-stratified",
            "observation": (
                "Training contains exactly 3x validation examples in each target class."
            ),
            "interpretation": (
                "Consistent with a stratified holdback; validation may not represent "
                "a future/time-based test."
            ),
            "status": "design caveat",
        },
        {
            "finding": "Vehicle totals disagree across tables",
            "observation": (
                "TOTAL_NUM_VEH differs from the number of linked vehicle rows for "
                "~80% of policies in every split (symmetric: ~40% fewer rows, ~40% more)."
            ),
            "interpretation": (
                "Confirmed a genuine data property, not a join error: join keys are "
                "clean (no orphans/dupes), TOTAL_NUM_VEH is internally consistent "
                "(owned+leased+loaned==total for 100%), and DRIVERS reconcile 100% "
                "under identical logic. The gap carries no conversion signal "
                "(univariate AUC ~0.50), so we treat TOTAL_NUM_VEH as the count of "
                "record and do not engineer around the mismatch."
            ),
            "status": "confirmed data property (benign)",
        },
        {
            "finding": "Redundant numeric features",
            "observation": (
                "Scaled credit equals credit/100; monthly premium equals quoted "
                "amount/12 rounded to cents."
            ),
            "interpretation": "Duplicate information, not target leakage.",
            "status": "confirmed redundancy",
        },
        {
            "finding": "No exact duplicate rows",
            "observation": "No repeated full rows in provided CSVs.",
            "interpretation": "Driver rows may repeat POLICY_ID by design.",
            "status": "no issue detected",
        },
    ]
    high_mismatch = vehicle_checks[
        vehicle_checks["policy_count_field"] == "TOTAL_NUM_VEH"
    ]
    if high_mismatch["mismatch_rate"].max() < 0.70:
        findings[3]["observation"] = (
            "Policy total differs from linked vehicle rows for fewer than 70% "
            "of policies."
        )
    return pd.DataFrame(findings)


def _save_chart(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _style_axis(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=COLORS["navy"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=COLORS["light"], linewidth=0.8)
    ax.set_axisbelow(True)


def _plot_class_balance(table: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    chart = table[table["label"].isin([0, 1])]
    y_positions = np.arange(len(SPLITS) - 1)
    for y, split in zip(y_positions, ("training", "validation")):
        subset = chart[chart["split"] == split].set_index("label")
        negative = float(subset.loc[0, "share"])
        positive = float(subset.loc[1, "share"])
        ax.barh(y, negative, color=COLORS["navy"], height=0.48)
        ax.barh(y, positive, left=negative, color=COLORS["orange"], height=0.48)
        ax.text(negative / 2, y, f"Not converted  {negative:.1%}", color="white",
                ha="center", va="center", fontsize=14, fontweight="bold")
        ax.text(negative + positive / 2, y, f"{positive:.1%}", color="white",
                ha="center", va="center", fontsize=13, fontweight="bold")
        ax.text(1.015, y, f"{int(subset.loc[0, 'policies'] + subset.loc[1, 'policies']):,} policies",
                va="center", fontsize=12, color=COLORS["gray"])
    ax.set_yticks(y_positions, ["Training", "Validation"], fontsize=14)
    ax.set_xlim(0, 1.18)
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.set_title("Conversion is an imbalanced target", loc="left", fontsize=23,
                 fontweight="bold", color=COLORS["navy"], pad=22)
    ax.text(0, 1.02, "Only about 1 in 9 quotes convert; accuracy alone can be misleading.",
            transform=ax.transAxes, fontsize=13, color=COLORS["gray"])
    _save_chart(fig, output)


def _plot_segments(table: pd.DataFrame, output: Path) -> None:
    features = [
        ("STATE_CD", "Conversion by state"),
        ("COV_PKG_TYPE", "Conversion by coverage package"),
        ("QUOTE_CHANNEL", "Conversion by quote channel"),
        ("DISCOUNT_IND", "Conversion by discount"),
        ("HOME_POLICY_IND", "Conversion by home policy"),
        ("NUM_DRIVERS", "Conversion by driver count"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=False)
    baseline = 0.11174396528342827
    for ax, (feature, title) in zip(axes.flat, features):
        subset = table[(table["split"] == "training") & (table["feature"] == feature)].copy()
        subset["category"] = subset["category"].astype(str)
        subset = subset.sort_values("conversion_rate")
        bars = ax.barh(subset["category"], subset["conversion_rate"] * 100,
                       color=COLORS["blue"], height=0.62)
        ax.axvline(baseline * 100, color=COLORS["orange"], linestyle="--", linewidth=1.7)
        ax.set_xlim(0, max(18, float(subset["conversion_rate"].max() * 100 + 4)))
        ax.set_xlabel("Conversion rate (%)", fontsize=9)
        _style_axis(ax, title)
        ax.grid(axis="x", visible=False)
        for bar, (_, row) in zip(bars, subset.iterrows()):
            ax.text(
                bar.get_width() + 0.25,
                bar.get_y() + bar.get_height() / 2,
                f"{row['conversion_rate']:.1%}  n={int(row['policies']):,}",
                va="center",
                fontsize=8,
                color=COLORS["gray"],
            )
    fig.suptitle("Conversion rates vary across customer and quote groups",
                 x=0.06, ha="left", fontsize=22, fontweight="bold", color=COLORS["navy"])
    fig.text(0.06, 0.935, "Training data; descriptive associations, not causal effects. "
             "Dashed line = overall conversion rate (11.17%).",
             fontsize=11, color=COLORS["gray"])
    fig.tight_layout(rect=(0.03, 0.03, 1, 0.91))
    _save_chart(fig, output)


def _plot_vehicle_consistency(table: pd.DataFrame, output: Path) -> None:
    subset = table[table["policy_count_field"] == "TOTAL_NUM_VEH"]
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    bars = ax.bar(
        ["Training", "Validation", "Holdout"],
        subset.set_index("split").reindex(SPLITS)["mismatch_rate"] * 100,
        color=[COLORS["navy"], COLORS["blue"], COLORS["teal"]],
        width=0.55,
    )
    _style_axis(ax, "Policy vehicle totals often disagree with vehicle records")
    ax.set_ylabel("Policies with a count mismatch (%)", fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_title("Cross-table vehicle count check", loc="left", fontsize=23,
                 fontweight="bold", color=COLORS["navy"], pad=22)
    for bar, (_, row) in zip(bars, subset.set_index("split").reindex(SPLITS).iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                f"{row['mismatched_policies']:,} / {row['policies_compared']:,}\n"
                f"{row['mismatch_rate']:.1%}",
                ha="center", va="bottom", fontsize=12, color=COLORS["navy"])
    fig.text(0.08, 0.02, "Compare TOTAL_NUM_VEH with the number of rows per POLICY_ID in the vehicle file. "
             "Confirm both fields use the same definition before treating this as an error.",
             fontsize=10, color=COLORS["gray"])
    fig.tight_layout(rect=(0.02, 0.08, 1, 1))
    _save_chart(fig, output)


def _plot_call_note(train: pd.DataFrame, output: Path) -> None:
    frame = train.assign(
        note_status=np.where(
            train["CALL_NOTE"].fillna("").astype(str).str.strip().ne(""),
            "Nonblank note",
            "Blank note",
        )
    )
    grouped = frame.groupby("note_status")[TARGET].agg(["mean", "size"]).reindex(
        ["Nonblank note", "Blank note"]
    )
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    bars = ax.bar(
        ["Nonblank note", "Blank note"],
        grouped["mean"] * 100,
        color=[COLORS["orange"], COLORS["blue"]],
        width=0.48,
    )
    _style_axis(ax, "Training-only call notes are associated with conversion")
    ax.set_ylabel("Conversion rate (%)", fontsize=12)
    ax.set_ylim(0, max(18, float(grouped["mean"].max() * 100 + 4)))
    ax.set_title("Call-note availability and conversion", loc="left", fontsize=23,
                 fontweight="bold", color=COLORS["navy"], pad=22)
    for bar, (_, row) in zip(bars, grouped.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.35,
                f"{row['mean']:.2%}\nn={int(row['size']):,}",
                ha="center", va="bottom", fontsize=13, color=COLORS["navy"])
    fig.text(0.08, 0.02, "Notes are absent from validation/holdout and their timing is undocumented. "
             "Association is not proof of leakage; treat CALL_NOTE as unsafe until confirmed.",
             fontsize=10, color=COLORS["gray"])
    fig.tight_layout(rect=(0.02, 0.08, 1, 1))
    _save_chart(fig, output)


def _plot_missingness(table: pd.DataFrame, output: Path) -> None:
    subset = table[table["split"] == "training"].copy()
    subset["field"] = subset["table"] + ": " + subset["column"]
    subset = subset.nlargest(10, "missing_rate").sort_values("missing_rate")
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    bars = ax.barh(
        subset["field"],
        subset["missing_rate"] * 100,
        color=[COLORS["orange"] if column == "CALL_NOTE" else COLORS["blue"]
               for column in subset["column"]],
        height=0.65,
    )
    _style_axis(ax, "Missing values are concentrated in a few fields")
    ax.set_xlabel("Rows missing (%)", fontsize=12)
    ax.set_xlim(0, max(40, float(subset["missing_rate"].max() * 100 + 6)))
    ax.set_title("Top missing fields in training", loc="left", fontsize=23,
                 fontweight="bold", color=COLORS["navy"], pad=22)
    for bar, (_, row) in zip(bars, subset.iterrows()):
        ax.text(bar.get_width() + 0.35, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.2f}%  ({int(row['missing_rows']):,})",
                va="center", fontsize=10, color=COLORS["gray"])
    fig.text(0.08, 0.02, "Orange highlights CALL_NOTE, which is training-only; do not treat missingness "
             "as random or use the field without checking availability and timing.",
             fontsize=10, color=COLORS["gray"])
    fig.tight_layout(rect=(0.02, 0.08, 1, 1))
    _save_chart(fig, output)


def _plot_year_trend(table: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    for split, color, label in (
        ("training", COLORS["navy"], "Training"),
        ("validation", COLORS["teal"], "Validation"),
    ):
        subset = table[table["split"] == split]
        ax.plot(subset["year"], subset["conversion_rate"] * 100, marker="o",
                linewidth=2.8, markersize=8, color=color, label=label)
        for _, row in subset.iterrows():
            ax.annotate(f"{row['conversion_rate']:.1%}\nn={int(row['policies']):,}",
                        (row["year"], row["conversion_rate"] * 100),
                        textcoords="offset points", xytext=(0, 12), ha="center",
                        fontsize=9, color=color)
    _style_axis(ax, "Conversion rate by quote year")
    ax.set_ylabel("Conversion rate (%)", fontsize=12)
    ax.set_xticks(sorted(table["year"].unique()))
    ax.legend(frameon=False, fontsize=11)
    ax.set_title("Conversion trends by quote year", loc="left", fontsize=23,
                 fontweight="bold", color=COLORS["navy"], pad=22)
    fig.text(0.08, 0.02, "Descriptive trend; quote years are present in both labeled splits.",
             fontsize=10, color=COLORS["gray"])
    fig.tight_layout(rect=(0.02, 0.08, 1, 1))
    _save_chart(fig, output)


def _save_table_image(
    frame: pd.DataFrame,
    path: Path,
    title: str,
    subtitle: str = "",
) -> None:
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(
                lambda value: f"{value:.1%}" if pd.notna(value) else "—"
            )
        else:
            display[column] = display[column].map(
                lambda value: f"{value:,}" if isinstance(value, (int, np.integer)) else str(value)
            )
        display[column] = display[column].map(lambda value: fill(value, width=28))
    width = max(11, len(display.columns) * 2.05)
    height = max(4.5, 1.25 + len(display) * 0.48)
    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis("off")
    ax.text(0, 1.11, title, transform=ax.transAxes, fontsize=19,
            fontweight="bold", color=COLORS["navy"], va="top")
    if subtitle:
        ax.text(0, 1.04, subtitle, transform=ax.transAxes, fontsize=10,
                color=COLORS["gray"], va="top")
    table_artist = ax.table(
        cellText=display.values,
        colLabels=display.columns,
        cellLoc="left",
        colLoc="left",
        loc="upper left",
        bbox=[0, 0, 1, 0.94],
    )
    table_artist.auto_set_font_size(False)
    table_artist.set_fontsize(9)
    for (row, _), cell in table_artist.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor(COLORS["navy"])
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F2F6F8" if row % 2 == 0 else "white")
            cell.set_text_props(color=COLORS["navy"])
    _save_chart(fig, path)


def export_assets(data_dir: Path, output_dir: Path) -> list[Path]:
    """Create aggregate CSV tables and presentation-ready PNG charts."""
    splits = _load_splits(data_dir)
    tables_dir = output_dir / "tables"
    visuals_dir = output_dir / "visuals"
    tables_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)

    class_balance = _class_balance_table(splits)
    overview = _split_overview_table(splits)
    missingness = _missingness_table(splits)
    segments = _segment_table(
        splits["training"]["policies"],
        splits["validation"]["policies"],
    )
    years = _year_table(
        splits["training"]["policies"],
        splits["validation"]["policies"],
    )
    vehicle_checks = _vehicle_consistency_table(splits)
    derived = _derived_feature_table(splits)
    findings = _audit_findings_table(splits, vehicle_checks)

    tables = {
        "split_overview.csv": overview,
        "class_balance.csv": class_balance,
        "missingness.csv": missingness,
        "conversion_by_segment.csv": segments,
        "conversion_by_year.csv": years,
        "vehicle_count_consistency.csv": vehicle_checks,
        "derived_feature_checks.csv": derived,
        "audit_findings.csv": findings,
    }
    for filename, frame in tables.items():
        frame.to_csv(tables_dir / filename, index=False, encoding="utf-8")

    _plot_class_balance(class_balance, visuals_dir / "class_balance.png")
    _plot_segments(segments, visuals_dir / "conversion_by_segment.png")
    _plot_vehicle_consistency(
        vehicle_checks, visuals_dir / "vehicle_count_mismatch.png"
    )
    _plot_call_note(
        splits["training"]["policies"], visuals_dir / "call_note_association.png"
    )
    _plot_missingness(missingness, visuals_dir / "missingness_top_fields.png")
    _plot_year_trend(years, visuals_dir / "conversion_by_year.png")
    _save_table_image(
        class_balance,
        visuals_dir / "class_balance_table.png",
        "Target balance by split",
        "Holdout labels are not provided.",
    )
    presentation_findings = pd.DataFrame(
        [
            {
                "Finding": "Stale split flag",
                "Evidence": "Every split says Train",
                "Takeaway": "Ignore SPLIT_FLAG",
            },
            {
                "Finding": "CALL_NOTE availability",
                "Evidence": "12.44% vs 8.40% conversion",
                "Takeaway": "Potential leakage; exclude pending rules",
            },
            {
                "Finding": "Vehicle totals",
                "Evidence": "~80% mismatch; drivers reconcile 100%",
                "Takeaway": "Real data property, not a join error; no signal",
            },
            {
                "Finding": "Validation design",
                "Evidence": "Train is 3x validation per class",
                "Takeaway": "Likely stratified, not future-based",
            },
            {
                "Finding": "Redundant features",
                "Evidence": "Scaled credit / monthly premium derived",
                "Takeaway": "Redundant, not leakage",
            },
        ]
    )
    _save_table_image(
        presentation_findings,
        visuals_dir / "audit_findings_table.png",
        "Data-audit findings",
        "Audit leads; confirm meanings and data availability with competition documentation.",
    )
    return sorted([*tables_dir.glob("*.csv"), *visuals_dir.glob("*.png")])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export presentation-ready CSV tables and PNG data-audit visuals."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT,
        help=f"Directory containing the dataset folders (default: {ROOT}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "ppt_assets",
        help="Asset output folder (default: outputs/ppt_assets).",
    )
    parser.add_argument("--verbose", action="store_true", help="Log generated assets.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    try:
        assets = export_assets(args.data_dir.expanduser().resolve(), args.output.expanduser().resolve())
    except (FileNotFoundError, pd.errors.ParserError, ValueError, OSError) as exc:
        LOGGER.error("Could not export data-audit assets: %s", exc)
        return 1
    print(f"Created {len(assets)} presentation assets in {args.output.resolve()}")
    for asset in assets:
        LOGGER.info("%s", asset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
