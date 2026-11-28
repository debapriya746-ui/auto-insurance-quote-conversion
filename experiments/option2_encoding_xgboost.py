"""Option 2: target / frequency encoding for high-cardinality categoricals.

The baseline one-hot-encodes everything (min_frequency=10). Here we route
high-cardinality columns (ZIP_CD, MAKE fields, etc. -- nunique > THRESHOLD in
training) through either sklearn's leak-free cross-fitted TargetEncoder or a
frequency encoder, keeping low-cardinality columns as one-hot. Low-card choice
isolates the encoding effect. Each variant is run with the baseline XGBoost
params AND with Option 1's tuned params, judged on the same validation set.

Baseline to beat: validation AUC 0.6767 (untuned), 0.6806 (tuned).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from xgboost import XGBClassifier

from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH_CARD_THRESHOLD = 20

TUNED = dict(
    n_estimators=641, max_depth=3, learning_rate=0.021473,
    min_child_weight=7, subsample=0.947966, colsample_bytree=0.703360,
    reg_lambda=9.969234, gamma=1.734112,
)
BASELINE = dict(
    n_estimators=600, max_depth=4, learning_rate=0.03,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
    reg_lambda=5.0, gamma=0.0,
)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Map each level to its training-set frequency; unseen -> 0."""

    def fit(self, X, y=None):
        self.maps_ = []
        for j in range(X.shape[1]):
            col = pd.Series(np.asarray(X)[:, j])
            self.maps_.append(col.value_counts(normalize=True).to_dict())
        return self

    def transform(self, X):
        X = np.asarray(X)
        out = np.zeros(X.shape, dtype=float)
        for j, m in enumerate(self.maps_):
            out[:, j] = pd.Series(X[:, j]).map(m).fillna(0.0).to_numpy()
        return out


def _load(split):
    key = {"train": ("train_policy", "train_drivers", "train_vehicles"),
           "valid": ("valid_features", "valid_drivers", "valid_vehicles")}[split]
    pol = pd.read_csv(qc.FILES[key[0]], dtype={"POLICY_ID": "string"})
    drv = pd.read_csv(qc.FILES[key[1]], dtype={"POLICY_ID": "string"})
    veh = pd.read_csv(qc.FILES[key[2]], dtype={"POLICY_ID": "string"})
    if split == "train":
        y = pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    else:
        tgt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
        y = tgt.reindex(pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    return pol, drv, veh, y


def _build_pipeline(features, high_card, low_card, numeric, encoder, params):
    const = SimpleImputer(strategy="constant", fill_value="__MISSING__")
    if encoder == "target":
        high_branch = Pipeline([("imp", const),
                                ("enc", TargetEncoder(random_state=SEED))])
    else:
        high_branch = Pipeline([("imp", const), ("enc", FrequencyEncoder())])
    pre = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("low", Pipeline([("imp", const),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]),
         low_card),
        ("high", high_branch, high_card),
    ], remainder="drop")
    clf = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                        random_state=SEED, n_jobs=-1, tree_method="hist", **params)
    return Pipeline([("pre", pre), ("xgb", clf)])


def main():
    tr_pol, tr_drv, tr_veh, y = _load("train")
    va_pol, va_drv, va_veh, vy = _load("valid")
    train = xgb._build_features(tr_pol, tr_drv, tr_veh)
    valid = xgb._build_features(va_pol, va_drv, va_veh)

    categorical = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [c for c in train.columns if c not in categorical]
    card = {c: train[c].nunique() for c in categorical}
    high_card = [c for c in categorical if card[c] > HIGH_CARD_THRESHOLD]
    low_card = [c for c in categorical if card[c] <= HIGH_CARD_THRESHOLD]
    print(f"High-cardinality (target/freq encoded, nunique>{HIGH_CARD_THRESHOLD}): "
          f"{ {c: card[c] for c in high_card} }")
    print(f"Low-cardinality (one-hot): {len(low_card)} columns")

    print(f"\n{'variant':<34}{'AUC':>9}{'prec@10':>9}{'lift':>8}{'brier':>9}")
    print("-" * 69)
    print(f"{'baseline one-hot (untuned)':<34}{0.6767:>9.4f}{0.2575:>9.4f}{2.304:>8.3f}{0.0953:>9.4f}")
    print(f"{'baseline one-hot (tuned)':<34}{0.6806:>9.4f}{0.2534:>9.4f}{2.268:>8.3f}{0.0950:>9.4f}")
    for enc in ("target", "frequency"):
        for label, params in (("untuned", BASELINE), ("tuned", TUNED)):
            model = _build_pipeline(train, high_card, low_card, numeric, enc, params)
            model.fit(train, y)
            m = qc._metrics(vy, model.predict_proba(valid)[:, 1])
            print(f"{enc + ' enc (' + label + ')':<34}{m['auc_roc']:>9.4f}"
                  f"{m['precision_at_top_decile']:>9.4f}{m['top_decile_lift']:>8.3f}"
                  f"{m['brier_score']:>9.4f}")


if __name__ == "__main__":
    main()
