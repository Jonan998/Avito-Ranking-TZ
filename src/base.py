"""Функции потерь LightGBM. Итоговая модель использует listwise()."""

import numpy as np
import lightgbm as lgb


def list_objective(y, sizes, idcg):
    """Минимизируем кросс-энтропию для каждой выдачи с весом sum(target/IDCG)."""
    if np.any(idcg <= 0) or np.sum(sizes) != len(y):
        raise ValueError("Each query must be complete and have a positive ideal DCG")
    group = np.repeat(np.arange(len(sizes)), sizes)
    starts = sizes.cumsum() - sizes
    gain = y / idcg
    total = np.add.reduceat(gain, starts)

    # Для оценки кривизны используем диагональную верхнюю границу вместо полной матрицы Гессе.
    def objective(raw, dataset):
        exp = np.exp(np.clip(raw, -35, 35))
        norm = np.add.reduceat(exp, starts)
        expected = exp * (total / norm)[group]
        return expected - gain, expected

    return objective


def listwise(x, y, sizes, idcg, rounds):
    params = dict(
        objective=list_objective(y, sizes, idcg),
        num_leaves=15,
        min_data_in_leaf=450,
        learning_rate=0.085,
        feature_fraction=0.8,
        lambda_l2=4,
        max_bin=63,
        num_threads=2,
        verbosity=-1,
        seed=123,
        force_col_wise=True,
        deterministic=True,
    )
    ds = lgb.Dataset(x.to_numpy(), label=y, group=sizes, feature_name=x.columns)
    return lgb.train(params, ds, num_boost_round=rounds)
