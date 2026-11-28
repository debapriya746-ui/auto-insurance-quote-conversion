"""Does trimming to the top-N features (by gain) help on validation?

Uses the ranking in outputs/feature_diagnostics.csv, trains LightGBM on train
for each top-N subset, evaluates on validation. Decides empirically whether the
low-gain tail is worth keeping now that the overfit categoricals are gone.
"""

from __future__ import annotations

import pandas as pd

from src.quote_conversion import (
    FILES,
    OUTPUT_DIR,
    _features,
    _gbm_model,
    _metrics,
    _prepare_categories,
)


def main() -> None:
    ranking = pd.read_csv(OUTPUT_DIR / "feature_diagnostics.csv")["feature"].tolist()

    train_pol = pd.read_csv(FILES["train_policy"])
    valid_pol = pd.read_csv(FILES["valid_features"])
    hold_pol = pd.read_csv(FILES["holdout_features"])
    valid_tgt = pd.read_csv(FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]

    y = train_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int)
    train = _features(train_pol, pd.read_csv(FILES["train_drivers"]), pd.read_csv(FILES["train_vehicles"]))
    valid = _features(valid_pol, pd.read_csv(FILES["valid_drivers"]), pd.read_csv(FILES["valid_vehicles"]))
    hold = _features(hold_pol, pd.read_csv(FILES["holdout_drivers"]), pd.read_csv(FILES["holdout_vehicles"]))

    y = y.reindex(train["POLICY_ID"]).reset_index(drop=True)
    valid_y = valid_tgt.reindex(valid["POLICY_ID"]).astype(int).reset_index(drop=True)
    for frame in (train, valid, hold):
        frame.drop(columns="POLICY_ID", inplace=True)
    train, valid, hold, _, _ = _prepare_categories(train, valid, hold)

    total = train.shape[1]
    print(f"{'top_N':>7}{'auc_roc':>12}{'prec@10%':>12}{'lift':>10}{'brier':>10}")
    print("-" * 51)
    for n in (20, 30, 40, 52, total):
        cols = ranking[:n]
        model = _gbm_model()
        model.fit(train[cols], y)
        proba = model.predict_proba(valid[cols])[:, 1]
        m = _metrics(valid_y, proba)
        tag = f"{n}" if n < total else f"{total}(all)"
        print(f"{tag:>7}{m['auc_roc']:>12.4f}{m['precision_at_top_decile']:>12.4f}"
              f"{m['top_decile_lift']:>10.4f}{m['brier_score']:>10.4f}")


if __name__ == "__main__":
    main()
