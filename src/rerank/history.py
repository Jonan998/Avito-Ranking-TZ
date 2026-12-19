"""Поправка по прошлым показам того же объявления по тому же запросу."""

import numpy as np
import polars as pl


def centered_ctr(rows):
    x = pl.col("pctr").clip(1.0e-4, 1.0).log()
    return rows.select(
        "item_id",
        "query",
        (x - x.mean().over("search_id")).clip(-1.5, 1.5).alias("rel"),
    )


def search_prior(history, current, last_day):
    """Сравниваем прошлый и текущий относительный логарифм pCTR. Для новых пар поправка равна нулю."""
    keys = ["item_id", "query"]
    left = history.filter(pl.col("day") <= last_day)
    # Сначала центрируем оценки по полным выдачам, включая выдачи без действий.
    old = centered_ctr(left)
    now = centered_ctr(current)
    # Лишние ключи удаляем после центрирования, чтобы сократить объём объединяемых данных.
    old = old.filter(pl.col("item_id").is_in(now["item_id"].unique().implode()))
    lookup = old.group_by(keys).agg(
        pl.len().alias("n"), pl.col("rel").mean().alias("previous")
    )
    joined = now.join(
        lookup, how="left", on=keys, validate="m:1", maintain_order="left"
    )
    support = np.minimum(
        np.log1p(joined["n"].fill_null(0).to_numpy().astype(float)), 1.1
    )
    delta = (
        joined.select((pl.col("previous") - pl.col("rel")).fill_null(0).clip(-1, 1))
        .to_series()
        .to_numpy()
    )
    return support + delta
