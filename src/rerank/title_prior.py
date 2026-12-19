"""Оценка влияния заголовков по завершённым выдачам обучающего периода."""

from functools import lru_cache

import numpy as np
import polars as pl
from src.features.vocab import tokens


def controls():
    """Признаки условной логит-модели для учёта популярности."""

    def read(name, cols):
        return pl.read_parquet(name + ".parquet", columns=cols.split())

    x = pl.concat(
        [
            read(
                "positive",
                "pctr age_relative user_item_views_7d user_item_hours_since_view price_vs_user_logcat_median_7d user_logcat_views_7d lp_relative",
            ),
            read(
                "train_match",
                "rare_soft_delta soft_delta precision_soft_delta budget_dev front2_delta cost_vs_match_abs",
            ),
            read("train_ctx", "price_pct price_top5"),
            read("train_extra", "ctr_z ctr_range budget_rank"),
        ],
        how="horizontal",
    )
    c = pl.col
    mat = x.select(
        c("pctr").clip(0.0001, 1.0).log(),
        c("ctr_z").clip(-3, 3),
        c("ctr_range"),
        c("age_relative").clip(-3, 3),
        c("user_item_views_7d").clip(0, 5).log1p(),
        c("user_item_hours_since_view").log1p(),
        c("budget_dev").clip(-3, 3),
        c("price_vs_user_logcat_median_7d").abs().clip(0, 4),
        c("budget_rank"),
        (c("user_logcat_views_7d") > 0).cast(pl.Float32).alias("history"),
        c("rare_soft_delta"),
        c("soft_delta"),
        c("precision_soft_delta"),
        c("front2_delta"),
        c("cost_vs_match_abs").clip(0, 3),
        c("price_top5").clip(0, 3),
        c("price_pct"),
        c("lp_relative").clip(-3, 3),
    ).to_numpy()
    return np.ascontiguousarray(np.nan_to_num(mat))


def residuals(x, sizes, y, ideal):
    """Выполняем пять шагов метода Ньютона с регуляризацией и оцениваем ожидаемый выигрыш."""
    if sizes.sum() != len(y) or len(x) != len(y) or np.any(ideal <= 0):
        raise ValueError("Expected complete training queries with positive IDCG")
    starts = sizes.cumsum() - sizes
    gain = y / ideal
    total = np.add.reduceat(gain, starts)
    w = np.zeros(x.shape[1])
    ridge = 10.0
    for step in range(6):
        u = np.exp((x @ w).clip(-20, 20))
        prob = u / np.repeat(np.add.reduceat(u, starts), sizes)
        expected = prob * np.repeat(total, sizes)
        err = gain - expected
        if step == 5:
            break
        means = np.add.reduceat(prob[:, None] * x, starts, axis=0)
        centered = x - np.repeat(means, sizes, axis=0)
        hess = centered.T @ (expected[:, None] * centered)
        w += np.linalg.solve(hess + np.eye(len(w)) * ridge, x.T @ err - w * ridge)
    return err, expected


def extra_terms(rows):
    get = lru_cache(120000)(tokens)
    for query, title in rows.select("query", "title").iter_rows():
        ask = set(get(query))
        yield [w for w in get(title) if w not in ask]


def fit_prior(rows, x, sizes, y, ideal):
    """Учитываем слово один раз на объявление. Оценки редких слов сглаживаем к нулю."""
    err, expected = residuals(x, sizes, y, ideal)
    if len(rows) != len(err):
        raise ValueError("Title and outcome counts differ")
    vocab = {}
    ids = []
    lengths = np.empty(len(rows), dtype=int)
    for i, words in enumerate(extra_terms(rows)):
        lengths[i] = len(words)
        for word in words:
            ids.append(vocab.setdefault(word, len(vocab)))
    indices = np.asarray(ids, dtype=int)
    del ids

    def totals(values):
        return np.bincount(
            indices, weights=np.repeat(values, lengths), minlength=len(vocab)
        )

    effect = totals(err) / (totals(expected) + 10.0)
    return dict(zip(vocab, effect))


def predict_prior(prior, rows):
    return np.fromiter(
        (sum(prior.get(w, 0.0) for w in terms) for terms in extra_terms(rows)),
        dtype=float,
        count=len(rows),
    )
