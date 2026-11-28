# Experiment log

A chronological record of what was tried, what worked, and what was learned. All numbers are ROC AUC. Phase 1 scored on the single train → validation split. Phases 2 and 3 scored on out-of-fold predictions from cross-validation on train + validation pooled (29,496 quotes).

---

## Phase 1: Baselines and the single-validation-split era

| Stage | Model / configuration | Script | Validation AUC |
|---|---|---|---|
| Baseline | LightGBM, overfit high-cardinality categoricals dropped (ZIP, MAKE_MODEL) | `src/quote_conversion.py` | ~0.66 |
| Baseline | XGBoost, primary-vehicle + driver × vehicle interaction (one-hot) | `src/train_xgboost.py` | 0.6767 |
| Tuning | XGBoost, CV-tuned hyperparameters | `experiments/option1_tune_xgboost.py` | 0.6806 |
| Encoding | Tuned XGBoost + frequency-encoded ZIP | `experiments/option2_encoding_xgboost.py` | 0.6846 |
| Ensemble | Tuned XGBoost + CatBoost, rank average | `experiments/option5_catboost.py` | 0.6867 |
| Tuning | CatBoost, tuned | `experiments/option7_tune_catboost.py` | 0.6909 |
| Blend | 0.85 CatBoost + 0.15 spline GLM | `experiments/option10_glm.py` | 0.6920 |

**Also tried in this phase:**
- **Price features (option4):** a leak-free "expected premium" regression and its residual.
- **Interactions (option8).**
- **Driver features (option6):** oldest and youngest driver, teen flag.
- **Category proportions (option3).**
- **Imputation (option11):** median vs model-based vs missingness flags.
- **Monotonic constraints (option12).**
- **An entity-embedding neural net (option13).**
- **Optuna tuning (option14).**
- **Out-of-fold stacking (option15).**

**Lesson:** the single validation split disagreed with the leaderboard. CatBoost + GLM topped validation, but the XGBoost + CatBoost tree ensemble scored better on holdout (~0.715). Optuna tuning on one 3-fold split also overfit. From here on, every decision used **repeated cross-validation on all labeled data**.

---

## Phase 2: Robust CV, feature stability, leakage checks

Evaluation moved to **frozen folds**: `RepeatedStratifiedKFold`, 5 folds × 3 repeats, seed 2026. Each candidate was compared with the baseline fold by fold (paired comparison). A change was accepted only if it beat the baseline by more than one standard deviation of the per-fold differences, a rule fixed before running.

| Idea | Script | Result |
|---|---|---|
| Tree ensemble with CV-chosen weights | `models/tree_ensemble_cv.py` | CatBoost OOF 0.6991, ensemble 0.6999 |
| Stable features via cross-fold permutation importance | `experiments/option19_stable_importance.py` | 107 → 32 features, **0.6991 → 0.7017** |
| Grouped permutation importance (correlated families) | `experiments/option20_grouped_importance.py` | Confirmed household age and education as top groups |
| Primary driver by household role | `experiments/option30_retest_primary_state.py` | +0.0007, lower variance |
| ZIP3 region + price quintile | `experiments/option32…option34` | Best single CatBoost **0.7045–0.7052** |
| Empirical-Bayes ZIP encoding | `experiments/option23…option23b` | An apparent 0.7229 was **leakage**. The nested re-test showed no gain. |
| POLICY_ID ordering leak probe | `experiments/option27_id_leakage_probe.py` | No leak |
| Adversarial validation (train vs holdout) | `diagnostics/adversarial_validation.py` | Same distribution, so random CV is valid |
| Explainable Boosting Machine | `experiments/option39_ebm.py` | Fails alone, passes in a blend |
| CatBoost + EBM + XGBoost rank blend | `models/generate_three_model_blend.py` | 0.7050, wins 15/15 folds vs CatBoost |
| Row-level (driver × vehicle) model, RealMLP, nested blend weights, vehicle-mix block, year-aware price | `option38`, `option42`, `option44`, `option43`, `option41` | All failed the pre-set rule |
| CALL_NOTE text field audit | `diagnostics/callnote_audit.py`, `experiments/option45_callnote_rules.py` | Templated text that restates existing columns. It is absent from holdout, so it was not used. |

**Lesson:** feature *selection* delivered most of the gain (≈87% of the ensemble's improvement). Ensembling added little on top.

---

## Phase 3: Hypothesis-driven variable selection (final model)

A structured rebuild in `variable_selection/`, step 1 → step 11. Each variable needed a written business hypothesis before it was tested. Selection used nested cross-validation and the one-standard-error rule.

**Result:** 52 raw columns → **16 features**. Each rung of the ladder below uses the same CatBoost settings on the same 15 folds:

| Rung | Columns | AUC | Gain | Folds won |
|---|---|---|---|---|
| Policy table only | 16 | 0.6403 | – | – |
| + driver-table roll-ups | 20 | 0.6826 | +0.0423 | 15/15 |
| + listed-vehicle count, price per car | 23 | 0.6927 | +0.0101 | 15/15 |
| Trim to the chosen 16 features | 16 | 0.7010 | +0.0083 | 15/15 |
| + price and education split by era (pre/post 2017) | 20 | 0.7021 | +0.0011 | 12/15 |
| + 4-model rank blend | 20 | **0.7050** | +0.0028 | 14/15 |

The final blend of CatBoost, per-era CatBoost, XGBoost and EBM is built in `variable_selection/step10_blend.py`.
