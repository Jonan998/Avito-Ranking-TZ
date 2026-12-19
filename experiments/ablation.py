"""Сравнение моделей с исключением целых выдач из обучающего периода."""

import numpy as np
from src.ensemble import zscore
from src.base import list_objective
import lightgbm as lgb


def pruned(x, v, y, g, idcg):
    ds = lgb.Dataset(x, label=y, group=g)
    params = dict(
        objective=list_objective(y, g, idcg),
        num_leaves=15,
        min_data_in_leaf=450,
        learning_rate=0.085,
        feature_fraction=0.8,
        lambda_l2=4,
        max_bin=63,
        num_threads=1,
        verbosity=-1,
        seed=123,
        force_col_wise=True,
        deterministic=True,
    )
    model = lgb.train(params, ds, num_boost_round=160)
    return model.predict(v, num_threads=1, raw_score=True)


def train_xgb(x, v, y, g):
    import xgboost as xgb

    params = dict(
        objective="rank:ndcg",
        eval_metric="ndcg@10",
        ndcg_exp_gain=False,
        max_depth=5,
        reg_lambda=4,
        min_child_weight=5,
        eta=0.08,
        subsample=0.9,
        colsample_bytree=0.8,
        max_bin=64,
        nthread=2,
        seed=703,
        tree_method="hist",
        lambdarank_pair_method="topk",
        lambdarank_num_pair_per_sample=10,
    )
    pool = xgb.QuantileDMatrix(x, label=y, group=g, nthread=2, max_bin=64)
    model = xgb.train(params, pool, num_boost_round=130)
    return model.inplace_predict(v)


def alternatives(x, v, y, g, idcg, sizes):
    out = {"gain_mix": pruned(x, v, y, g, idcg), "xgb_mix": train_xgb(x, v, y, g)}
    # В пределах одного обучающего окна для всех моделей отбираем одни и те же признаки.
    # Все пять моделей прогнозируют одни и те же будущие дни.
    folds = np.random.default_rng(202612).permutation(len(g)) % 5
    estimates = []
    for k in range(5):
        row = np.repeat(folds != k, g)
        pred = pruned(x.T[:, row].T, v, y[row], g[folds != k], idcg[row])
        estimates.append(zscore(sizes, pred))
    out["bag_mix"] = np.mean(estimates, axis=0)
    return out
