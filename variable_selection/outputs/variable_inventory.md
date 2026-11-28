# Variable inventory

| feature | theme | hypothesis | expected_direction | auc_2015_16 | auc_2017_18 | mean_drop | positive_fits | direction_2015_16 | direction_2017_18 | regulatory_flag | decision | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AGE_MEAN | Household | Mid-life households are settled buyers | ? | 0.593 | 0.594 | 0.0331 | 15.0 | curved | curved | Age: allowed in most states but scrutinised for fairness | KEEP | in the smallest set within one standard error of the best (step 6) |
| AGE_MIN | Household | A young driver raises price and hesitation | + | 0.568 | 0.561 | 0.0331 | 15.0 | curved | curved | Age: allowed in most states but scrutinised for fairness | KEEP | in the smallest set within one standard error of the best (step 6) |
| AGE_MAX | Household | Oldest driver age adds life-stage information | ? | 0.524 | 0.524 | 0.0331 | 15.0 | - | - | Age: allowed in most states but scrutinised for fairness | KEEP | in the smallest set within one standard error of the best (step 6) |
| EDU_SHARE | Household | Educated households compare and decide faster | + | 0.539 | 0.609 | 0.024 | 15.0 | + | + | Education: restricted in several states; strong income and race proxy | KEEP | in the smallest set within one standard error of the best (step 6) |
| QUOTE_YEAR | Time | Market conditions change over the years | ? |  |  | 0.0176 | 15.0 | - | curved |  | KEEP | in the smallest set within one standard error of the best (step 6) |
| ERA_2017 | Time | Market rules changed in 2017 | ? |  |  | 0.0176 | 15.0 | curved | curved |  | KEEP | in the smallest set within one standard error of the best (step 6) |
| VEH_ROWS | Vehicle | Cars actually listed on the quote show real coverage need; the policy-table count disagrees in about 80% of quotes | ? | 0.512 | 0.514 | 0.0173 | 15.0 | - | curved |  | KEEP | in the smallest set within one standard error of the best (step 6) |
| DRIVER_X_VEH_ROWS_GROUP | Vehicle | Household shape: drivers (1-2, 3, 4+) by listed cars (1-2, 3-4, 5+) | ? | 0.571 | 0.597 | 0.0173 | 15.0 | levels | levels |  | KEEP | in the smallest set within one standard error of the best (step 6) |
| LOG_QUOTED_AMT | Price | Higher premium means less likely to buy | - | 0.593 | 0.524 | 0.016 | 15.0 | - | - |  | KEEP | in the smallest set within one standard error of the best (step 6) |
| PRICE_PER_VEHICLE | Price | Premium per car shows how expensive the quote feels | - | 0.581 | 0.522 | 0.016 | 15.0 | - | - |  | KEEP | in the smallest set within one standard error of the best (step 6) |
| CAT_ZONE | Geography | High catastrophe zone means a higher price | - | 0.573 | 0.545 | 0.0137 | 15.0 | - | - |  | KEEP | in the smallest set within one standard error of the best (step 6) |
| PRIOR_CARRIER_GRP | Customer | Customers leaving some carriers are easier to win | ? | 0.544 | 0.567 | 0.009 | 15.0 | levels | levels |  | KEEP | in the smallest set within one standard error of the best (step 6) |
| ZIP3 | Geography | Local market region | ? | 0.55 | 0.578 | 0.0071 | 15.0 | levels | levels | ZIP code: geographic proxy; redlining and disparate-impact concerns | KEEP | in the smallest set within one standard error of the best (step 6) |
| STATE_CD | Geography | Market competition differs by state | ? | 0.546 | 0.561 | 0.0062 | 15.0 | levels | levels |  | KEEP | in the smallest set within one standard error of the best (step 6) |
| DISCOUNT_IND | Customer | A discount makes the offer more attractive | + | 0.54 | 0.497 | 0.0048 | 15.0 | levels | levels |  | KEEP | in the smallest set within one standard error of the best (step 6) |
| COV_PKG_TYPE | Customer | Richer package means higher price, so less likely | ? | 0.58 | 0.522 | 0.0025 | 15.0 | levels | levels |  | KEEP | in the smallest set within one standard error of the best (step 6) |
| SPLIT_FLAG | Raw column |  |  |  |  |  |  |  |  |  | DROP (cleaning) | constant: values ['Train'] in labeled and holdout |
| POLICY_ID | Raw column |  |  |  |  |  |  |  |  |  | DROP (cleaning) | identifier, no meaning |
| CALL_NOTE | Raw column |  |  |  |  |  |  |  |  |  | DROP (cleaning) | in holdout=False; in validation=False; written after the quote (explains why not bound); present exactly when CREDIT_SCORE>=600 in 100.0% of training rows |
| MONTHLY_PREMIUM | Raw column |  |  |  |  |  |  |  |  |  | DROP (cleaning) | = QUOTED_AMT / 12 in 100.0% of rows |
| CREDIT_SCORE_SCALED | Raw column |  |  |  |  |  |  |  |  |  | DROP (cleaning) | = CREDIT_SCORE / 100 in 100.0% of rows |
| SAFETY_SCORE_ADJ | Raw column |  |  |  |  |  |  |  |  |  | DROP (cleaning) | = 1.25 x SAFETY_RATING in 100.0% of rows |
| DRIVER_AGE_MONTHS | Raw column |  |  |  |  |  |  |  |  |  | DROP (cleaning) | = 12 x DRIVER_AGE in 100.0% of rows |
| VEHICLE_AGE_MONTHS | Raw column |  |  |  |  |  |  |  |  |  | DROP (cleaning) | = 12 x VEHICLE_AGE in 100.0% of rows |
| DEPRECIATION_FACTOR | Raw column |  |  |  |  |  |  |  |  |  | DROP (cleaning) | correlation with VEHICLE_AGE = 0.999 (age-based formula) |
| OWNER_SHARE | Household | Home owners are more stable buyers | + | 0.537 | 0.555 | 0.0017 | 14.0 | + | + |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| DEPENDENT_CNT | Household | Dependents such as teens raise the price | - | 0.561 | 0.55 | 0.0017 | 14.0 | - | - |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| PRIMARY_MAKE | Vehicle | Car make reflects customer segment | ? | 0.512 | 0.528 | 0.0014 | 13.0 | levels | levels |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| CREDIT_SCORE | Customer | Better credit means a more stable buyer | + | 0.579 | 0.519 | 0.0011 | 11.0 | + | + | Credit-based insurance score: banned or limited in CA, MA, HI, MI and others | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| NUM_DRIVERS | Household | More drivers means more people must agree | - | 0.556 | 0.536 | 0.0011 | 14.0 | - | curved |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| SAFETY_RATING_MEAN | Household | Safer drivers get better prices | + | 0.525 | 0.524 | 0.001 | 13.0 | + | + |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| ACCIDENT_FREE_MIN | Household | The worst driver record drives the price | + | 0.508 | 0.49 | 0.001 | 13.0 | curved | curved |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| VEH_SAFETY_MEAN | Vehicle | Safer cars need cheaper cover | + | 0.501 | 0.503 | 0.0004 | 8.0 | curved | curved |  | DROP | no signal alone (step 3) and not stable in the model (step 4) |
| ANTI_THEFT_SHARE | Vehicle | Anti-theft devices lower the price | + | 0.503 | 0.483 | 0.0004 | 8.0 | curved | curved |  | DROP | no signal alone (step 3) and not stable in the model (step 4) |
| GARAGE_SHARE | Vehicle | Garaged cars lower the price | + | 0.506 | 0.487 | 0.0004 | 8.0 | + | + |  | DROP | no signal alone (step 3) and not stable in the model (step 4) |
| HOME_POLICY_IND | Customer | Home policy holders bundle, so more likely to buy | + | 0.529 | 0.499 | 0.0002 | 9.0 | levels | levels |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| COMMUTE_MEAN | Household | Heavier use means a higher price | - | 0.514 | 0.491 | 0.0002 | 7.0 | - | - |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| MILEAGE_MEAN | Vehicle | Heavier use means a higher price | - | 0.514 | 0.488 | 0.0002 | 7.0 | curved | + |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| QUOTE_MONTH | Time | Renewal season affects shopping | ? | 0.494 | 0.499 | 0.0002 | 9.0 | - | - |  | DROP | no signal alone (step 3) and not stable in the model (step 4) |
| MALE_SHARE | Household | Gender mix, tested only so it can be reported | ? | 0.531 | 0.525 | 0.0001 | 8.0 | - | - | Gender: banned as a rating factor in several states (e.g. CA, MA, HI, MI, PA, MT, NC) | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| TELEMATICS_SHARE | Household | Telematics opt-in shows engagement | + | 0.525 | 0.495 | 0.0001 | 8.0 | - | - |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| VEH_AGE_MEAN | Vehicle | Older cars need cheaper cover | ? | 0.489 | 0.483 | 0.0001 | 8.0 | - | - |  | DROP | no signal alone (step 3) and not stable in the model (step 4) |
| VEH_AGE_MAX | Vehicle | The oldest car shows the fleet life stage | ? | 0.504 | 0.494 | 0.0001 | 8.0 | + | + |  | DROP | no signal alone (step 3) and not stable in the model (step 4) |
| FINANCED_SHARE | Vehicle | Leased or loaned cars need lender sign-off | - | 0.499 | 0.518 | 0.0001 | 7.0 | curved | curved |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| PRIMARY_PARKING | Geography | Street parking means higher risk and price | ? | 0.505 | 0.499 | 0.0 | 10.0 | levels | levels |  | DROP | no signal alone (step 3) and not stable in the model (step 4) |
| QUOTE_CHANNEL | Behaviour | Agent quotes convert better than aggregator quotes | ? | 0.507 | 0.486 | -0.0 | 7.0 | levels | levels |  | DROP | no signal alone (step 3) and not stable in the model (step 4) |
| DAYS_TO_FOLLOWUP | Behaviour | Slow follow-up loses the customer | - | 0.508 | 0.496 | -0.0 | 7.0 | + | curved |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| MARRIED_SHARE | Household | Married households are more stable buyers | + | 0.533 | 0.479 | -0.0001 | 5.0 | - | - | Marital status: restricted in some states; proxy concerns | DROP | has some signal, but the chosen smaller set does as well (step 6) |
| MULTI_QUOTE_IND | Behaviour | Multi-quote shoppers are price-driven | - | 0.499 | 0.487 | -0.0001 | 5.0 | curved | curved |  | DROP | no signal alone (step 3) and not stable in the model (step 4) |
| PRIOR_CLAIMS_CNT | Customer | More claims raise prices elsewhere, so may switch | ? | 0.482 | 0.476 | -0.0002 | 2.0 | curved | curved |  | DROP | no signal alone (step 3) and not stable in the model (step 4) |
| TOTAL_NUM_VEH | Vehicle | More cars means a bigger premium | ? | 0.488 | 0.505 | -0.0002 | 5.0 | + | + |  | DROP | no signal alone (step 3) and not stable in the model (step 4) |
| VEH_PER_DRIVER | Vehicle | Spare cars per driver change needs | ? | 0.54 | 0.507 | -0.0002 | 5.0 | + | + |  | DROP | has some signal, but the chosen smaller set does as well (step 6) |
