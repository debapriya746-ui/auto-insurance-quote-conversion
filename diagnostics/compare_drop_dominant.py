"""Does dropping the two overfit categoricals help the real metric?

Trains the same LightGBM on train, evaluates on validation, with and without
ZIP_CD and VEHICLE_MAKE_MODEL_mode. If they are noise, removing them should
hold or improve validation AUC / top-decile precision while shrinking the model.
"""

from __future__ import annotations

import pandas as pd

from src.quote_conversion import (
    FILES,
    _features,
    _gbm_model,
    _metrics,
    _prepare_categories,
)

DROP = ["ZIP_CD", "VEHICLE_MAKE_MODEL_mode"]


def main() -> None:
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

    train, valid, hold, _, categorical = _prepare_categories(train, valid, hold)

    def evaluate(cols_to_drop):
        tr = train.drop(columns=cols_to_drop)
        va = valid.drop(columns=cols_to_drop)
        model = _gbm_model()
        model.fit(tr, y)
        proba = model.predict_proba(va)[:, 1]
        m = _metrics(valid_y, proba)
        return tr.shape[1], m

    n_full, full = evaluate([])
    n_drop, dropped = evaluate(DROP)

    print(f"{'metric':<26}{'ALL features':>16}{'drop ZIP+MAKE':>16}{'delta':>12}")
    print("-" * 70)
    print(f"{'feature count':<26}{n_full:>16}{n_drop:>16}{n_drop - n_full:>12}")
    for key in ("auc_roc", "precision_at_top_decile", "top_decile_lift", "brier_score"):
        d = dropped[key] - full[key]
        print(f"{key:<26}{full[key]:>16.4f}{dropped[key]:>16.4f}{d:>+12.4f}")


if __name__ == "__main__":
    main()
