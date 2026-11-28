# Predicting Auto-Insurance Quote Conversion

An end-to-end tabular machine-learning project from the **2026 Travelers University Modeling Competition (UMC)**. The task: estimate the probability that an auto-insurance quote converts into a bound policy.

The model gives every quote a conversion score and ranks quotes from most to least likely to convert. A business can use that ranking in several ways, for example:
- prioritizing agent follow-up when time is limited
- targeting marketing or retention spend
- testing pricing and discount strategies on specific segments
- forecasting new-business volume
- finding the segments where quotes are least likely to convert

| | |
|---|---|
| **Data** | 29,496 labeled quotes (2015–2018) across 3 linked tables + 7,375 unlabeled holdout quotes |
| **Base rate** | 11.2% of quotes convert |
| **Final model** | Equal-weight rank blend of 4 models (CatBoost, per-era CatBoost, XGBoost, Explainable Boosting Machine) on **16 selected features** |
| **Holdout performance** | Competition leaderboard ROC AUC: **0.707 private** (final ranking) · 0.725 public |
| **Cross-validated performance** | ROC AUC **0.705 ± 0.011** (15 folds) · top 10% of quotes convert at **29%** (**2.6× lift**) · top 20% of quotes hold **42%** of all converters |
| **Stack** | Python · pandas · scikit-learn · CatBoost · XGBoost · LightGBM · InterpretML (EBM) · SHAP · Optuna |

**How performance was measured.** The 7,375 holdout quotes have no public labels. They were scored only by the competition leaderboard, and the private score is the final, unseen evaluation. The cross-validated numbers use **out-of-fold predictions**: the 29,496 labeled quotes (training + validation sets) are split into 5 folds, repeated 3 times, and each quote is scored by a model that never saw it during training. The cross-validated AUC (0.705) closely matched the private holdout AUC (0.707), so the validation setup was a reliable guide to real performance.

![Decile lift and cumulative gains](deck/figures/fig_m2_decile_lift.png)
*Out-of-fold predictions on the 29,496 labeled quotes, sorted by score and cut into 10 equal groups. Left: the actual conversion rate in each group (group 1 = highest scores). Right: the share of all converters captured when quotes are worked from the highest score down, compared with random order.*

---

## Highlights

- **Feature engineering beat model complexity.** Summarizing the driver and vehicle tables per household added **+0.062 AUC**. Blending four models added only +0.003.
- **The validation methodology was tested and then replaced.** The single train/validation split disagreed with the leaderboard. Every later decision used **5 × 3 repeated stratified CV** with paired, fold-by-fold comparisons and an acceptance rule fixed *before* each experiment ran. The cross-validated AUC of 0.705 predicted the private holdout score of 0.707 almost exactly.
- **Leakage was caught and discarded.** An apparent +0.02 AUC from target-encoded ZIP codes came from validation labels leaking into the encoding. A nested cross-fitting re-test showed no real gain.
- **A tempting text field was audited, not used.** The free-text `CALL_NOTE` looked predictive (12.4% vs 8.4% conversion). An audit showed it is templated text that exists exactly when credit score ≥ 600, restates columns already in the data, and is absent from the holdout set.
- **A market regime change was found in the raw data.** Before 2017, price drove buying. After 2017, household education did. The final model gives price and education a separate column per era.
- **Variable selection was hypothesis-driven.** Each of 52 raw columns needed a written business hypothesis. Selection used nested CV and the one-standard-error rule, which cut the data to 16 features. Regulated variables (age, education, credit, ZIP, …) are flagged and their AUC cost is measured.

---

## The problem and the data

Three tables join on `POLICY_ID`:

| Table | Grain | Example fields |
|---|---|---|
| `policies` | 1 row per quote (target `CONVERT_IND`) | quote date, state, ZIP, quoted premium, credit score, coverage package, prior carrier, sales channel |
| `drivers` | 1–6 rows per quote | age, gender, marital status, education, safety rating, accident-free years |
| `vehicles` | 1–n rows per quote | make/model, vehicle age, annual mileage, ownership (owned/loaned/leased) |

**How the join works.** A raw join would pair every driver with every car: 3 drivers × 4 cars = 12 rows, and the same sale counted 12 times. Instead, each one-to-many table is **aggregated to one row per quote** (mean/min/max for numbers, share for yes/no fields, a count of listed vehicles).

Averages alone hide households, so the minimum and maximum are kept too. Example: a household aged 40, 17 and 18 has an average age of 25, yet no one in it is 25. Households with a driver under 25 convert at 10.6% versus 15.4% without one, even when their average ages match.

> The competition data belongs to Travelers and is **not included** in this repository.

---

## Approach

### 1. Exploratory analysis → a regime change in 2017
![Price and education effects by era](deck/figures/fig_e2_regime_evidence.png)

Quote volume fell 57% in January 2017, and buying behavior changed with it. This is visible in a plain pivot table, with no model involved.

### 2. Feature engineering, measured one step at a time
![Feature ablation ladder](deck/figures/fig_a1_ablation.png)

Each rung uses the same CatBoost settings on the same 15 folds; only the columns change. The right panel shows ideas that were tested and rejected.

### 3. Variable selection ([`variable_selection/`](variable_selection/))
| Step | What it does |
|---|---|
| 1 Hypotheses | A business hypothesis + expected direction for every candidate |
| 2 Cleaning | Remove IDs, constants, leakage, exact copies; check drift |
| 3 Univariate | Out-of-fold AUC per variable, overall and per era, vs a shuffled copy |
| 4 Multivariate | Grouped permutation importance inside **nested** CV |
| 5 Business review | Direction check (SHAP) + regulatory/fairness flags |
| 6 Parsimony | Smallest set within one standard error of the best |
| 7–9 | Inventory, add-back test, new feature ideas |
| 10 Final blend | 4-model rank blend → final predictions |
| 11 Face validity | Can business-friendly features be added without hurting AUC? |

The final 16 features are household age (mean, min, max), education share, quote year and era, log premium, price per vehicle, listed-vehicle count, a driver × vehicle count group, CAT zone, prior carrier, ZIP3 region, state, discount flag and coverage package. Every decision is logged in [`variable_inventory.md`](variable_selection/outputs/variable_inventory.md).

### 4. Models
| Model | Why it is in the blend | CV AUC |
|---|---|---|
| CatBoost | Strong on categoricals (ZIP3, state, carrier) via ordered target statistics | 0.702 |
| CatBoost, one per era | The two markets need different splits | 0.701 |
| XGBoost | A different boosting implementation and encoding, so different errors | 0.700 |
| Explainable Boosting Machine | Additive and fully interpretable; a different inductive bias | 0.695 |
| **Rank-average blend** | Errors partly cancel and no weights are fitted | **0.705** |

Logistic regression and a spline GLM set the linear floor, about 0.089 AUC below the trees.

---

## Repository structure

```
├── src/                  core pipeline shared by every script
│   ├── quote_conversion.py   paths, table aggregation, baseline models (logistic regression and LightGBM), metrics
│   └── train_xgboost.py      XGBoost features: primary vehicle, driver x vehicle groups
├── variable_selection/   FINAL MODEL: hypothesis-driven selection, step1 ... step11
├── experiments/          option1 ... option45, one idea per script (chronological)
├── models/               scripts that refit candidate models / blends on all labeled data
├── diagnostics/          leakage probes, adversarial validation, audits, interpretation
├── eda/                  exploratory analysis (figures + statistical tables)
├── deck/                 presentation figures, tables and the scripts that build them
├── outputs/              CV results, feature importance, SHAP plots
├── configs/              tuned hyperparameters and blend weights (JSON)
└── docs/experiment_log.md   what was tried, in order, with results
```

**Suggested reading order:**
1. [`src/quote_conversion.py`](src/quote_conversion.py): how the three tables become one row per quote.
2. [`variable_selection/vs_common.py`](variable_selection/vs_common.py), then `step1` → `step10`: the final pipeline.
3. [`docs/experiment_log.md`](docs/experiment_log.md): the full experiment history.
4. Any `experiments/optionN_*.py`. Each docstring states the hypothesis, the baseline and the decision rule.

---

## Running it

```bash
pip install -r requirements.txt
```

1. Place the competition folders (`2026-travelers-umc-training/`, `-validation/`, `-holdout/`) and `sample_submission.csv` in the repository root.
2. Run every script **as a module from the repository root**:

```bash
python -m src.quote_conversion                       # baseline pipeline
python -m variable_selection.step1_hypotheses        # ... through step10_blend (final model)
python -m experiments.option19_stable_importance     # any single experiment
```

- Results are written to `outputs/` and predictions to `submissions/`. The submissions folder is created automatically and is git-ignored.
- The slide builders in `deck/build/*.js` need Node.js: run `npm install` inside `deck/build/` first.

---

## Lessons learned

1. **Validate the validation.** A single split can rank models wrongly. Repeated CV with paired comparisons is slower but trustworthy.
2. **Fix the decision rule before seeing the result.** Most "improvements" were within fold-to-fold noise (±0.003 AUC).
3. **Be suspicious of big jumps.** The one large gain in the project was leakage.
4. **Understand the data-generating process.** The call-note audit and the 2017 regime finding came from reading the data, not from tuning a model.
5. **Simple and explained beats complex and opaque.** 16 features in an interpretable blend scored as well as 107 engineered features.

---

*Team project for the Travelers University Modeling Competition 2026, University of Connecticut.*
