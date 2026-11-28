"""Option 13: entity-embedding neural net as a diverse base learner.

A tabular NN with learned embeddings for categoricals learns a fundamentally
different function than trees, so even if its standalone AUC is lower it can add
ensemble diversity (the same reason the GLM helped). ZIP is frequency-encoded
(embedding it would re-overfit the noise we already diagnosed); other categoricals
get embeddings; numerics are median-imputed + standardized.

Reports NN AUC, its correlation with CatBoost/GLM, and whether adding it to the
blend beats the current best (CatBoost 0.6909, CatBoost+GLM blend 0.6920).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from experiments.option2_encoding_xgboost import FrequencyEncoder
from experiments.option10_glm import _glm
from models.generate_tuned_submissions import CATBOOST_TUNED
from src import quote_conversion as qc
from src import train_xgboost as xgb

SEED = 2026
HIGH_CARD_THRESHOLD = 20
torch.manual_seed(SEED)
np.random.seed(SEED)


def _read(key):
    return pd.read_csv(qc.FILES[key], dtype={"POLICY_ID": "string"})


class TabularNN(nn.Module):
    def __init__(self, cardinalities, n_numeric):
        super().__init__()
        self.embs = nn.ModuleList()
        emb_total = 0
        for card in cardinalities:
            dim = int(min(50, (card + 1) // 2))
            dim = max(dim, 2)
            self.embs.append(nn.Embedding(card + 1, dim))  # +1 for unknown/0
            emb_total += dim
        self.emb_drop = nn.Dropout(0.05)
        self.bn_num = nn.BatchNorm1d(n_numeric) if n_numeric else None
        in_dim = emb_total + n_numeric
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, x_cat, x_num):
        e = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        e = self.emb_drop(torch.cat(e, dim=1)) if e else torch.empty(x_num.size(0), 0)
        n = self.bn_num(x_num) if self.bn_num is not None else x_num
        return self.mlp(torch.cat([e, n], dim=1)).squeeze(1)


def _encode(train, valid):
    cat_all = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    card = {c: train[c].nunique() for c in cat_all}
    zip_cols = [c for c in cat_all if card[c] > HIGH_CARD_THRESHOLD]  # ZIP -> freq-encode
    emb_cols = [c for c in cat_all if c not in zip_cols]
    num_cols = [c for c in train.columns if c not in cat_all]

    # categorical -> integer codes (0 = unknown/missing), vocab from train
    vocabs, cards = {}, []
    tr_cat, va_cat = {}, {}
    for c in emb_cols:
        cats = pd.Index(train[c].astype("string").dropna().unique())
        mapping = {v: i + 1 for i, v in enumerate(cats)}
        vocabs[c] = mapping
        tr_cat[c] = train[c].astype("string").map(mapping).fillna(0).astype(int).to_numpy()
        va_cat[c] = valid[c].astype("string").map(mapping).fillna(0).astype(int).to_numpy()
        cards.append(len(cats))

    # ZIP frequency-encode -> numeric
    fe = FrequencyEncoder().fit(train[zip_cols].astype("string").to_numpy())
    tr_zip = fe.transform(train[zip_cols].astype("string").to_numpy())
    va_zip = fe.transform(valid[zip_cols].astype("string").to_numpy())

    # numerics: median impute + standardize (train stats)
    med = train[num_cols].median()
    tr_num = train[num_cols].fillna(med).to_numpy()
    va_num = valid[num_cols].fillna(med).to_numpy()
    tr_num = np.concatenate([tr_num, tr_zip], axis=1)
    va_num = np.concatenate([va_num, va_zip], axis=1)
    mu, sd = tr_num.mean(0), tr_num.std(0) + 1e-6
    tr_num = (tr_num - mu) / sd
    va_num = (va_num - mu) / sd

    Xtc = np.stack([tr_cat[c] for c in emb_cols], axis=1) if emb_cols else np.zeros((len(train), 0), int)
    Xvc = np.stack([va_cat[c] for c in emb_cols], axis=1) if emb_cols else np.zeros((len(valid), 0), int)
    return (Xtc, tr_num.astype(np.float32)), (Xvc, va_num.astype(np.float32)), cards


def _train_nn(tr, va_x, y, cards, seed=SEED):
    torch.manual_seed(seed)
    Xc, Xn = tr
    idx_tr, idx_es = train_test_split(np.arange(len(y)), test_size=0.15, random_state=seed, stratify=y)
    dev = "cpu"
    model = TabularNN(cards, Xn.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
    loss_fn = nn.BCEWithLogitsLoss()  # plain BCE; pos_weight distorted ranking

    def batches(ic, inn, iy, bs=512, shuffle=True):
        order = np.random.permutation(len(iy)) if shuffle else np.arange(len(iy))
        for i in range(0, len(iy), bs):
            j = order[i:i + bs]
            yield (torch.tensor(ic[j]), torch.tensor(inn[j]), torch.tensor(iy[j], dtype=torch.float32))

    yv = y.to_numpy()
    best_auc, best_state, patience = 0.0, None, 0
    for epoch in range(80):
        model.train()
        for bc, bn, by in batches(Xc[idx_tr], Xn[idx_tr], yv[idx_tr]):
            opt.zero_grad()
            loss = loss_fn(model(bc, bn), by)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(torch.tensor(Xc[idx_es]), torch.tensor(Xn[idx_es]))).numpy()
        auc = roc_auc_score(yv[idx_es], p)
        if auc > best_auc + 1e-4:
            best_auc, best_state, patience = auc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 12:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(va_x[0]), torch.tensor(va_x[1]))).numpy(), best_auc


def main():
    tr_pol = _read("train_policy")
    y = tr_pol.set_index("POLICY_ID")["CONVERT_IND"].astype(int).reset_index(drop=True)
    va_pol = _read("valid_features")
    vt = pd.read_csv(qc.FILES["valid_target"]).set_index("POLICY_ID")["CONVERT_IND"]
    vy = vt.reindex(va_pol["POLICY_ID"]).astype(int).reset_index(drop=True)

    train = xgb._build_features(tr_pol, _read("train_drivers"), _read("train_vehicles"))
    valid = xgb._build_features(va_pol, _read("valid_drivers"), _read("valid_vehicles"))

    # NN (average 3 seeds for stability)
    tr, va_x, cards = _encode(train, valid)
    nn_preds = []
    for s in (SEED, 7, 42):
        p, es_auc = _train_nn(tr, va_x, y, cards, seed=s)
        nn_preds.append(p)
        print(f"NN seed {s}: early-stop val AUC {es_auc:.4f}, holdout-val AUC {roc_auc_score(vy, p):.4f}")
    p_nn = np.mean(nn_preds, axis=0)

    # CatBoost + GLM (references)
    cat = train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    def prep(f):
        o = f.copy()
        for c in cat:
            o[c] = o[c].astype("object").where(o[c].notna(), "__MISSING__").astype(str)
        return o
    i_tr, i_es = train_test_split(np.arange(len(y)), test_size=0.15, random_state=SEED, stratify=y)
    cb = CatBoostClassifier(cat_features=cat, iterations=3000, loss_function="Logloss",
                            eval_metric="AUC", random_seed=SEED, verbose=False, thread_count=-1,
                            od_type="Iter", od_wait=150, **CATBOOST_TUNED)
    cb.fit(Pool(prep(train).iloc[i_tr], y.iloc[i_tr], cat_features=cat),
           eval_set=Pool(prep(train).iloc[i_es], y.iloc[i_es], cat_features=cat), use_best_model=True)
    p_cat = cb.predict_proba(Pool(prep(valid), cat_features=cat))[:, 1]
    glm = _glm(train); glm.fit(train, y); p_glm = glm.predict_proba(valid)[:, 1]

    auc = lambda p: roc_auc_score(vy, p)
    print(f"\nNN alone AUC:   {auc(p_nn):.4f}")
    print(f"CatBoost AUC:   {auc(p_cat):.4f}")
    print(f"GLM AUC:        {auc(p_glm):.4f}")
    print(f"corr NN-Cat={np.corrcoef(p_nn,p_cat)[0,1]:.3f}  NN-GLM={np.corrcoef(p_nn,p_glm)[0,1]:.3f}")
    print(f"\n{'blend':<34}{'AUC':>9}")
    print("-" * 43)
    print(f"{'CatBoost + 0.15 GLM (current best)':<34}{auc(0.85*p_cat+0.15*p_glm):>9.4f}")
    for wn in (0.1, 0.15, 0.2, 0.3):
        print(f"{f'Cat + {wn:.2f} NN':<34}{auc((1-wn)*p_cat+wn*p_nn):>9.4f}")
    for wn in (0.1, 0.15, 0.2):
        p = 0.70*p_cat + 0.15*p_glm + wn*p_nn
        print(f"{f'Cat + 0.15 GLM + {wn:.2f} NN':<34}{auc(p/p.sum()*len(p) if False else 0.70*p_cat+0.15*p_glm+wn*p_nn):>9.4f}")


if __name__ == "__main__":
    main()
