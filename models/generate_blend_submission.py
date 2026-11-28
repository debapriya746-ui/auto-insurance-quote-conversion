"""Generate the strongest candidate: seed-averaged CatBoost + GLM blend.

Blend = 0.85 * (seed-averaged tuned CatBoost) + 0.15 * (spline GLM). The GLM adds
ensemble diversity (corr 0.835 with CatBoost) worth +0.0011 validation AUC; the
seed averaging keeps the CatBoost component robust. The CatBoost component is
reused from submissions/submission_catboost_seedavg.csv (holdout probabilities),
so we only fit the GLM here (on train + validation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.option10_glm import _glm
from src import quote_conversion as qc
from src import train_xgboost as xgb

W_GLM = 0.15
CAT_FILE = qc.ROOT / "submissions" / "submission_catboost_seedavg.csv"
OUT = qc.ROOT / "submissions" / "submission_catboost_glm_blend.csv"


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


def main():
    # CatBoost component: reuse the already-generated seed-averaged holdout probs.
    cat_sub = pd.read_csv(CAT_FILE, dtype={"POLICY_ID": "string"})

    # GLM component: fit on train + validation.
    tr_pol = _read("train_policy")
    y_tr = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    y_va = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)
    ho_pol = _read("holdout_features")

    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))
    holdout = xgb._build_features(ho_pol, _read("holdout_drivers"), _read("holdout_vehicles"))
    X = pd.concat([train, valid], ignore_index=True)
    y = pd.concat([y_tr, y_va], ignore_index=True)

    glm = _glm(X)
    glm.fit(X, y)
    p_glm = pd.DataFrame({"POLICY_ID": ho_pol["POLICY_ID"].to_numpy(),
                          "GLM": glm.predict_proba(holdout)[:, 1]})

    merged = cat_sub.merge(p_glm, on="POLICY_ID", how="inner", validate="one_to_one")
    if len(merged) != len(ho_pol):
        raise ValueError("CatBoost and GLM holdout IDs do not align 1:1.")
    print(f"CatBoost vs GLM holdout correlation: "
          f"{np.corrcoef(merged['CONVERT_IND_PRED'], merged['GLM'])[0,1]:.3f}")

    blend = (1 - W_GLM) * merged["CONVERT_IND_PRED"].to_numpy() + W_GLM * merged["GLM"].to_numpy()
    sub = pd.DataFrame({"POLICY_ID": merged["POLICY_ID"], "CONVERT_IND_PRED": blend})

    template = pd.read_csv(qc.ROOT / "sample_submission.csv").columns.tolist()
    if sub.columns.tolist() != template or sub["POLICY_ID"].duplicated().any() or len(sub) != len(ho_pol):
        raise ValueError("Submission validation failed.")
    if not np.isfinite(blend).all() or ((blend < 0) | (blend > 1)).any():
        raise ValueError("Invalid probabilities.")
    sub.to_csv(OUT, index=False, float_format="%.10f")
    print(f"Saved {len(sub):,} -> {OUT}  (mean={blend.mean():.4f})")


if __name__ == "__main__":
    main()
