"""CALL_NOTE audit: what is actually in the train-only text field, and can it help?

Finding (reproduced by this script): CALL_NOTE is TEMPLATED SYNTHETIC text of the
form "Why quote: <phrase>. Why not bound: <phrase>", and every objection phrase is
a deterministic rendering of a structured column that is ALSO in holdout:

  objection phrase group        fires iff                              exceptions
  ----------------------------  -------------------------------------  ----------
  lienholder / leasing company  NUM_LOANED_VEH + NUM_LEASED_VEH > 0    0
  multiple drivers must agree   NUM_DRIVERS >= 3                       0
  CAT zone / storm exposure     CAT_ZONE >= 4                          0
  package too low / too high    COV_PKG_TYPE in {Low, High}            0 (Medium never)
  price / "$X was too steep"    $ amount == QUOTED_AMT exactly         0 of 4697

Two further facts that kill the "distill a proxy objection model" idea:
  * The price objection is NOT threshold-driven: QUOTED_AMT distribution is the
    same for rows with and without it (mean 3392 vs 3303). It carries no signal
    beyond QUOTED_AMT, which the model already has.
  * Note PRESENCE is exactly CREDIT_SCORE >= 600 - zero exceptions in either
    direction (15,184 notes all at >=600; 6,938 blanks all at <600). So the
    0.1244 vs 0.0840 convert gap between note / no-note rows is purely the
    credit-score effect, and the has-note flag is redundant on a column that IS
    in holdout. (COV_PKG_TYPE and CAT_ZONE look predictive of missingness only
    because they correlate with CREDIT_SCORE; the threshold is the real rule.)

There is also NO target leakage: the literal string "Why not bound" appears in
100% of non-null notes (15,184/15,184) regardless of CONVERT_IND, so the note
does not encode the outcome.

Conclusion: CALL_NOTE is a narrative rendering of X. It contains no information
that is not already in the structured columns, so no text model - TF-IDF+SVD,
BERT, or an OOF proxy classifier - can transfer signal to holdout. Its value is
as a FEATURE-DISCOVERY and PRESENTATION instrument: it names which columns and
which thresholds the data generator treats as drivers of non-conversion.
option45_callnote_rules.py tests those thresholds as explicit features.
"""

from __future__ import annotations

import pandas as pd

from src import quote_conversion as qc

GROUPS = {
    "LIEN_LEASE": r"lienholder|leas|lessor",
    "BUNDLE": r"bundl|home polic|home carrier",
    "PACKAGE": r"package|coverage is more than|leaner package",
    "DRIVERS": r"driver|household",
    "CAT": r"\bcat\b|storm",
    "PRICE": r"\$|budget|steep|premium|willing to pay",
    "FRICTION": r"unclear|couldn't resolve",
}


def main():
    d = pd.read_csv(qc.FILES["train_policy"])
    note = d["CALL_NOTE"]
    print(f"rows {len(d):,} | note present {note.notna().sum():,} | missing {note.isna().sum():,}")
    print(f"unique notes {note.nunique():,} | convert rate overall {d['CONVERT_IND'].mean():.4f}\n")

    s = d[note.notna()].copy()
    nb = s["CALL_NOTE"].str.extract(r"Why not bound:\s*(.*)$")[0].fillna("").str.lower()
    has_nb = s["CALL_NOTE"].str.contains("Why not bound")
    print(f'literal "Why not bound" in {int(has_nb.sum()):,}/{len(s):,} notes; convert rate among'
          f' them {s.loc[has_nb, "CONVERT_IND"].mean():.4f} vs {d["CONVERT_IND"].mean():.4f} overall'
          f' -> the note does NOT encode the outcome\n')

    for g, pat in GROUPS.items():
        s[g] = nb.str.contains(pat, regex=True)

    print("=== objection group: count, convert rate ===")
    print(pd.DataFrame({g: [int(s[g].sum()), s.loc[s[g], "CONVERT_IND"].mean()] for g in GROUPS},
                       index=["count", "convert_rate"]).T.sort_values("count", ascending=False).to_string())

    lien = (s["NUM_LOANED_VEH"].fillna(0) + s["NUM_LEASED_VEH"].fillna(0)) > 0
    checks = [
        ("LIEN_LEASE", "NUM_LOANED_VEH+NUM_LEASED_VEH > 0", lien),
        ("DRIVERS", "NUM_DRIVERS >= 3", s["NUM_DRIVERS"] >= 3),
        ("CAT", "CAT_ZONE >= 4", s["CAT_ZONE"] >= 4),
        ("PACKAGE", "COV_PKG_TYPE in {Low,High}", s["COV_PKG_TYPE"].isin(["Low", "High"])),
    ]
    print("\n=== is each objection a DETERMINISTIC function of a holdout-available column? ===")
    for g, desc, cond in checks:
        viol = int((s[g] & ~cond).sum())
        print(f"  {g:<11} fires iff {desc:<38} violations: {viol:>5}   "
              f"(fires on {s.loc[cond, g].mean():.1%} of rows where condition holds)")

    amt = pd.to_numeric(nb.str.extract(r"\$([\d,]+)")[0].str.replace(",", ""), errors="coerce")
    m = amt.notna()
    print(f"\n  PRICE   $ amount == QUOTED_AMT exactly: "
          f"{int((amt[m].round() == s.loc[m, 'QUOTED_AMT'].round()).sum()):,} / {int(m.sum()):,}")
    print("  PRICE   QUOTED_AMT mean with objection %.0f vs without %.0f  -> no threshold, no extra signal"
          % (s.loc[s["PRICE"], "QUOTED_AMT"].mean(), s.loc[~s["PRICE"], "QUOTED_AMT"].mean()))

    print("\n=== note PRESENCE is exactly CREDIT_SCORE >= 600 ===")
    cs = pd.to_numeric(d["CREDIT_SCORE"], errors="coerce")
    print(pd.crosstab(cs >= 600, note.notna(), dropna=False).to_string())
    print(f"  notes missing at score >=600: {int(((cs >= 600) & note.isna()).sum())}")
    print(f"  notes present at score  <600: {int(((cs < 600) & note.notna()).sum())}")
    print(f"  convert rate: note {d.loc[note.notna(), 'CONVERT_IND'].mean():.4f} vs "
          f"no-note {d.loc[note.isna(), 'CONVERT_IND'].mean():.4f} "
          f"-> this gap is the CREDIT_SCORE effect, not note information")
    print("\nDONE")


if __name__ == "__main__":
    main()
